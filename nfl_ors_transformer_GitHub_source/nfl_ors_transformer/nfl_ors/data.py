"""Participant alignment and train-scope-only normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class DataBundle:
    proteins: np.ndarray
    ids: np.ndarray
    feature_names: list[str]
    participants: pd.DataFrame
    teacher_inner: np.ndarray
    teacher_full: np.ndarray
    conditional_nfl: np.ndarray

    def indices(self, scope: str) -> tuple[np.ndarray, np.ndarray]:
        if scope == "inner":
            train = np.flatnonzero(self.participants.inner_role.to_numpy() == "train")
            evaluation = np.flatnonzero(self.participants.inner_role.to_numpy() == "validation")
            teacher = self.teacher_inner
        elif scope == "full":
            train = np.flatnonzero(self.participants.dataset_role.to_numpy() == "development")
            evaluation = np.flatnonzero(self.participants.dataset_role.to_numpy() == "held_out_test")
            teacher = self.teacher_full
        else:
            raise ValueError("scope must be inner or full")
        if not len(train) or not len(evaluation) or np.intersect1d(train, evaluation).size:
            raise ValueError(f"Invalid {scope} training/evaluation roles")
        if not np.isfinite(teacher[train]).all() or not np.isfinite(self.conditional_nfl[train]).all():
            raise ValueError(f"Missing {scope} training targets")
        if scope == "inner" and not np.isfinite(teacher[evaluation]).all():
            raise ValueError("Missing inner-validation teacher scores")
        return train, evaluation


def _unique_ids(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if "n_eid" not in frame or frame.n_eid.isna().any() or frame.n_eid.duplicated().any():
        raise ValueError(f"{label} requires unique, nonmissing n_eid")
    return frame.set_index("n_eid", verify_integrity=True)


def load_data(paths: dict[str, str], outcome: str, n_features: int) -> DataBundle:
    matrix = np.load(Path(paths["matrix_npy"]), mmap_mode="r")
    if matrix.ndim != 2 or matrix.shape[1] != n_features or matrix.dtype != np.float32:
        raise ValueError("Protein matrix must be float32 [participants, n_features]")
    ids_frame = pd.read_csv(paths["matrix_ids_csv"], dtype={"n_eid": "string"})
    matrix_ids = _unique_ids(ids_frame, "matrix_ids")
    if len(matrix_ids) != len(matrix):
        raise ValueError("Matrix rows and ID rows differ")
    ids = matrix_ids.index.astype(str).to_numpy()

    manifest = pd.read_csv(paths["protein_manifest_csv"])
    if "workflow_column" not in manifest or len(manifest) != n_features:
        raise ValueError("Protein manifest does not match the matrix width")
    features = manifest.workflow_column.astype(str).tolist()
    if len(set(features)) != n_features:
        raise ValueError("Duplicate protein names")
    if "gene_symbol" in manifest and manifest.gene_symbol.astype(str).str.upper().eq("NEFL").any():
        raise ValueError("NEFL is excluded from this protein input")

    participants = _unique_ids(
        pd.read_csv(paths["participants_csv"], dtype={"n_eid": "string"}),
        "participants",
    )
    if set(participants.index) != set(ids):
        raise ValueError("Participant and matrix ID sets differ")
    participants = participants.reindex(ids)
    needed = {"dataset_role", "inner_role", "NfL_z", "predicted_nfl", "predicted_sigma"}
    if missing := needed - set(participants.columns):
        raise ValueError(f"Participant columns missing: {sorted(missing)}")

    teacher_file = pd.read_csv(paths["teacher_scores_csv"], dtype={"n_eid": "string"})
    if "outcome" not in teacher_file:
        raise ValueError("Teacher scores require an outcome column")
    teacher = _unique_ids(teacher_file[teacher_file.outcome.eq(outcome)].copy(), "teacher")
    if set(teacher.index) != set(ids):
        raise ValueError("Teacher and matrix ID sets differ for the outcome")
    teacher = teacher.reindex(ids)
    for column in ("innertrain_clinical_lasso_lp", "clinical_lasso_lp"):
        if column not in teacher:
            raise ValueError(f"Missing teacher column: {column}")

    nfl = participants.NfL_z.to_numpy(dtype=np.float64)
    prediction = participants.predicted_nfl.to_numpy(dtype=np.float64)
    sigma = participants.predicted_sigma.to_numpy(dtype=np.float64)
    if not np.isfinite(nfl).all() or not np.isfinite(prediction).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Invalid conditional-NfL components")
    conditional_nfl = (nfl - prediction) / sigma
    if "conditional_nfl" in participants:
        stored = participants.conditional_nfl.to_numpy(dtype=np.float64)
        if not np.isfinite(stored).all() or np.max(np.abs(conditional_nfl + stored)) > 1e-8:
            raise ValueError("Signed conditional NfL does not match the source column")

    for start in range(0, len(matrix), 512):
        if not np.isfinite(matrix[start : start + 512]).all():
            raise ValueError(f"Nonfinite protein values at matrix rows {start} onward")
    bundle = DataBundle(
        matrix,
        ids,
        features,
        participants.reset_index(),
        teacher.innertrain_clinical_lasso_lp.to_numpy(dtype=np.float64),
        teacher.clinical_lasso_lp.to_numpy(dtype=np.float64),
        conditional_nfl.astype(np.float32),
    )
    bundle.indices("inner")
    bundle.indices("full")
    return bundle


def fit_input_scaling(matrix: np.ndarray, train_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = 0
    total = np.zeros(matrix.shape[1], dtype=np.float64)
    squared = np.zeros(matrix.shape[1], dtype=np.float64)
    for start in range(0, len(train_indices), 256):
        x = np.asarray(matrix[train_indices[start : start + 256]], dtype=np.float64)
        total += x.sum(axis=0)
        squared += (x * x).sum(axis=0)
        count += len(x)
    mean = total / count
    sd = np.sqrt(np.maximum(squared / count - mean * mean, 0))
    if not np.isfinite(sd).all() or (sd <= 1e-8).any():
        raise ValueError("Constant or nonfinite protein in training cohort")
    return mean.astype(np.float32), sd.astype(np.float32)


def fit_target_scaling(values: np.ndarray, train_indices: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    mean = float(np.mean(values[train_indices]))
    sd = float(np.std(values[train_indices], ddof=0))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Constant or nonfinite training target")
    return ((values - mean) / sd).astype(np.float32), {"mean": mean, "sd": sd}


def standardized_rows(
    matrix: np.ndarray, indices: np.ndarray, mean: np.ndarray, sd: np.ndarray
) -> np.ndarray:
    return ((np.asarray(matrix[indices], dtype=np.float32) - mean) / sd).astype(
        np.float32, copy=False
    )
