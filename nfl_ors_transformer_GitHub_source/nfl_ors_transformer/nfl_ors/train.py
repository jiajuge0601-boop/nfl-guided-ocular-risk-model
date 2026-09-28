"""Inner-validation selection and full-development student training."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .data import DataBundle, fit_input_scaling, fit_target_scaling, load_data, standardized_rows
from .losses import LossWeights, loss_components
from .model import ModelConfig, ProteomicTransformer


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _attention(device: torch.device):
    return sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]) if device.type == "cuda" else nullcontext()


def _autocast(device: torch.device):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _training_config(config: dict) -> tuple[ModelConfig, LossWeights, dict]:
    model = ModelConfig(**config["model"])
    training = config["training"]
    weights = LossWeights(
        teacher=float(training["teacher_loss_weight"]),
        conditional_nfl=float(training["conditional_nfl_loss_weight"]),
        reconstruction=float(training["reconstruction_loss_weight"]),
    )
    effective = int(training["effective_batch_size"])
    micro = int(training["microbatch_size"])
    if effective < 1 or micro < 1 or micro > effective:
        raise ValueError("Invalid effective or microbatch size")
    if int(training["patience"]) < 1 or int(training["max_epochs"]) < 1:
        raise ValueError("Invalid patience or max_epochs")
    return model, weights, training


def _fit_scales(bundle: DataBundle, train_idx: np.ndarray, scope: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict]:
    mean, sd = fit_input_scaling(bundle.proteins, train_idx)
    teacher = bundle.teacher_inner if scope == "inner" else bundle.teacher_full
    teacher_z, teacher_scale = fit_target_scaling(teacher, train_idx)
    connfl_z, connfl_scale = fit_target_scaling(bundle.conditional_nfl, train_idx)
    return mean, sd, {"teacher": teacher_z, "connfl": connfl_z}, {
        "teacher": teacher_scale,
        "conditional_nfl": connfl_scale,
        "conditional_nfl_definition": "(NfL_z - predicted_nfl) / predicted_sigma",
        "fit_scope": scope,
    }


def _save_scaling(output_dir: Path, bundle: DataBundle, mean: np.ndarray, sd: np.ndarray, targets: dict) -> None:
    protein_path = output_dir / "protein_scaling.csv"
    target_path = output_dir / "target_scaling.json"
    if protein_path.exists():
        old = pd.read_csv(protein_path)
        if (old.workflow_column.astype(str).tolist() != bundle.feature_names
                or not np.allclose(old["mean"], mean, rtol=1e-6, atol=1e-6)
                or not np.allclose(old["sd"], sd, rtol=1e-6, atol=1e-6)):
            raise ValueError(f"Saved protein scaling differs from current training data: {protein_path}")
    else:
        pd.DataFrame({"workflow_column": bundle.feature_names, "mean": mean, "sd": sd}).to_csv(
            protein_path, index=False
        )
    if target_path.exists():
        if json.loads(target_path.read_text(encoding="utf-8")) != targets:
            raise ValueError(f"Saved target scaling differs from current training data: {target_path}")
    else:
        _write_json(target_path, targets)


def _batch_loss(
    model: ProteomicTransformer,
    bundle: DataBundle,
    indices: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
    targets: dict[str, np.ndarray],
    weights: LossWeights,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    proteins = torch.as_tensor(standardized_rows(bundle.proteins, indices, mean, sd), device=device)
    teacher = torch.as_tensor(targets["teacher"][indices], device=device)
    connfl = torch.as_tensor(targets["connfl"][indices], device=device)
    with _attention(device), _autocast(device):
        output = model(proteins)
        return loss_components(output, proteins, teacher, connfl, weights)


def _train_epoch(
    model: ProteomicTransformer,
    optimizer: torch.optim.Optimizer,
    bundle: DataBundle,
    train_idx: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
    targets: dict[str, np.ndarray],
    weights: LossWeights,
    training: dict,
    experiment: dict,
    epoch: int,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    epoch_seed = (
        int(experiment["batch_seed"])
        + int(experiment["split_id"]) * 100003
        + epoch * 7919
        + int(experiment["batch_stream_index"])
    )
    order = np.random.default_rng(epoch_seed).permutation(len(train_idx))
    totals = {key: 0.0 for key in ("teacher_mse", "conditional_nfl_mse", "reconstruction_mse", "total")}
    effective = int(training["effective_batch_size"])
    micro = int(training["microbatch_size"])
    for start in range(0, len(order), effective):
        batch_idx = train_idx[order[start : start + effective]]
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(batch_idx), micro):
            part_idx = batch_idx[offset : offset + micro]
            parts = _batch_loss(model, bundle, part_idx, mean, sd, targets, weights, device)
            (parts["total"] * (len(part_idx) / len(batch_idx))).backward()
            for name in totals:
                totals[name] += float(parts[name].detach()) * len(part_idx)
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {f"train_{name}": value / len(train_idx) for name, value in totals.items()}


@torch.inference_mode()
def _validation_losses(
    model: ProteomicTransformer,
    bundle: DataBundle,
    valid_idx: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
    targets: dict[str, np.ndarray],
    weights: LossWeights,
    training: dict,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals = {key: 0.0 for key in ("teacher_mse", "conditional_nfl_mse", "reconstruction_mse", "total")}
    micro = int(training["microbatch_size"])
    for start in range(0, len(valid_idx), micro):
        part_idx = valid_idx[start : start + micro]
        parts = _batch_loss(model, bundle, part_idx, mean, sd, targets, weights, device)
        for name in totals:
            totals[name] += float(parts[name]) * len(part_idx)
    return {f"validation_{name}": value / len(valid_idx) for name, value in totals.items()}


@torch.inference_mode()
def _score(
    model: ProteomicTransformer,
    bundle: DataBundle,
    indices: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
    training: dict,
    device: torch.device,
) -> pd.DataFrame:
    model.eval()
    result: dict[str, list[np.ndarray]] = {"student_score": [], "connfl_prediction": []}
    batch_size = int(training["inference_batch_size"])
    for start in range(0, len(indices), batch_size):
        part_idx = indices[start : start + batch_size]
        x = torch.as_tensor(standardized_rows(bundle.proteins, part_idx, mean, sd), device=device)
        with _attention(device), _autocast(device):
            output = model(x, decode=False)
        for name in result:
            result[name].append(output[name].float().cpu().numpy())
    return pd.DataFrame({
        "n_eid": bundle.ids[indices],
        **{name: np.concatenate(values) for name, values in result.items()},
    })


def _save_checkpoint(path: Path, model: ProteomicTransformer, optimizer: torch.optim.Optimizer, state: dict) -> None:
    torch.save({
        **state,
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": _rng_state(),
    }, path)


def _new_model(config: ModelConfig, experiment: dict, training: dict, device: torch.device):
    _seed(int(experiment["initialization_seed"]))
    model = ProteomicTransformer(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    return model, optimizer


def _inner(bundle: DataBundle, config: dict, output: Path, device: torch.device) -> dict:
    model_config, weights, training = _training_config(config)
    experiment = config["experiment"]
    train_idx, valid_idx = bundle.indices("inner")
    mean, sd, targets, target_scales = _fit_scales(bundle, train_idx, "inner")
    target_scales["teacher_column"] = "innertrain_clinical_lasso_lp"
    inner_dir = output / "inner"
    inner_dir.mkdir(parents=True, exist_ok=True)
    _save_scaling(inner_dir, bundle, mean, sd, target_scales)
    model, optimizer = _new_model(model_config, experiment, training, device)
    history_path = inner_dir / "history.csv"
    state_path = inner_dir / "checkpoint_last.pt"
    history = pd.read_csv(history_path).to_dict("records") if history_path.exists() else []
    best_epoch, best_value, no_improvement, start_epoch = None, float("inf"), 0, 0
    if state_path.exists():
        checkpoint = torch.load(state_path, map_location=device, weights_only=False)
        if checkpoint.get("model_config") != asdict(model_config) or checkpoint.get("experiment") != experiment:
            raise ValueError("Inner resume checkpoint configuration differs")
        start_epoch = int(checkpoint["epoch"])
        if len(history) != start_epoch or [int(row["epoch"]) for row in history] != list(range(1, start_epoch + 1)):
            raise ValueError("Inner checkpoint and history epochs differ")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        _restore_rng(checkpoint["rng_state"])
        best_epoch = int(checkpoint["best_epoch"])
        best_value = float(checkpoint["best_value"])
        no_improvement = int(checkpoint["no_improvement"])
    elif history:
        raise ValueError("Inner history exists without a resume checkpoint")
    if no_improvement >= int(training["patience"]) and start_epoch:
        selection = {
            "selected_epoch": best_epoch,
            "last_epoch": start_epoch,
            "validation_total_loss": best_value,
            "criterion": "minimum inner-validation total loss; earliest epoch on ties",
        }
        _write_json(inner_dir / "selection.json", selection)
        return selection
    for epoch in range(start_epoch + 1, int(training["max_epochs"]) + 1):
        started = time.perf_counter()
        train = _train_epoch(model, optimizer, bundle, train_idx, mean, sd, targets, weights, training, experiment, epoch, device)
        valid = _validation_losses(model, bundle, valid_idx, mean, sd, targets, weights, training, device)
        value = valid["validation_total"]
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite validation loss")
        improved = value < best_value
        if improved:
            best_epoch, best_value, no_improvement = epoch, value, 0
        else:
            no_improvement += 1
        row = {"epoch": epoch, **train, **valid, "seconds": time.perf_counter() - started, "best_epoch": best_epoch}
        history.append(row)
        epoch_path = inner_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        state = {"epoch": epoch, "best_epoch": best_epoch, "best_value": best_value, "no_improvement": no_improvement,
                 "model_config": asdict(model_config), "experiment": experiment}
        _save_checkpoint(epoch_path, model, optimizer, state)
        shutil.copyfile(epoch_path, state_path)
        if improved:
            shutil.copyfile(epoch_path, inner_dir / "checkpoint_best.pt")
        pd.DataFrame(history).to_csv(history_path, index=False)
        if no_improvement >= int(training["patience"]):
            break
    if best_epoch is None:
        raise RuntimeError("No inner-validation epoch completed")
    selection = {
        "selected_epoch": best_epoch,
        "last_epoch": int(history[-1]["epoch"]),
        "validation_total_loss": best_value,
        "criterion": "minimum inner-validation total loss; earliest epoch on ties",
    }
    _write_json(inner_dir / "selection.json", selection)
    return selection


def _full(bundle: DataBundle, config: dict, output: Path, selection: dict, device: torch.device) -> None:
    model_config, weights, training = _training_config(config)
    experiment = config["experiment"]
    train_idx, test_idx = bundle.indices("full")
    mean, sd, targets, target_scales = _fit_scales(bundle, train_idx, "full")
    target_scales["teacher_column"] = "clinical_lasso_lp"
    full_dir = output / "full_development"
    full_dir.mkdir(parents=True, exist_ok=True)
    _save_scaling(full_dir, bundle, mean, sd, target_scales)
    model, optimizer = _new_model(model_config, experiment, training, device)
    history_path = full_dir / "history.csv"
    state_path = full_dir / "checkpoint_last.pt"
    history = pd.read_csv(history_path).to_dict("records") if history_path.exists() else []
    start_epoch = 0
    if state_path.exists():
        checkpoint = torch.load(state_path, map_location=device, weights_only=False)
        if (checkpoint.get("model_config") != asdict(model_config)
                or checkpoint.get("experiment") != experiment
                or int(checkpoint.get("selected_epoch", -1)) != int(selection["selected_epoch"])
                or int(checkpoint.get("last_epoch", -1)) != int(selection["last_epoch"])):
            raise ValueError("Full-development resume checkpoint configuration differs")
        start_epoch = int(checkpoint["epoch"])
        if len(history) != start_epoch or [int(row["epoch"]) for row in history] != list(range(1, start_epoch + 1)):
            raise ValueError("Full-development checkpoint and history epochs differ")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        _restore_rng(checkpoint["rng_state"])
    elif history:
        raise ValueError("Full-development history exists without a resume checkpoint")
    selected_epoch = int(selection["selected_epoch"])
    last_epoch = int(selection["last_epoch"])
    if not (1 <= selected_epoch <= last_epoch):
        raise ValueError("Invalid inner selection")
    for epoch in range(start_epoch + 1, last_epoch + 1):
        started = time.perf_counter()
        train = _train_epoch(model, optimizer, bundle, train_idx, mean, sd, targets, weights, training, experiment, epoch, device)
        row = {"epoch": epoch, **train, "seconds": time.perf_counter() - started}
        history.append(row)
        epoch_path = full_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        _save_checkpoint(epoch_path, model, optimizer, {"epoch": epoch, "selected_epoch": selected_epoch,
                         "last_epoch": last_epoch, "model_config": asdict(model_config), "experiment": experiment})
        shutil.copyfile(epoch_path, state_path)
        if epoch == selected_epoch:
            shutil.copyfile(epoch_path, full_dir / "selected_checkpoint.pt")
        pd.DataFrame(history).to_csv(history_path, index=False)
    selected = full_dir / "selected_checkpoint.pt"
    if not selected.exists():
        raise FileNotFoundError(selected)
    state = torch.load(selected, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    for role, indices in (("development", train_idx), ("held_out_test", test_idx)):
        scores = _score(model, bundle, indices, mean, sd, training, device)
        scores.insert(1, "dataset_role", role)
        scores.to_csv(full_dir / f"{role}_scores.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("inner", "full", "all"), default="all")
    args = parser.parse_args()
    path = args.config.resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    config["data"] = {key: str((base / value).resolve()) for key, value in config["data"].items()}
    output = (base / config["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_config, weights, training = _training_config(config)
    bundle = load_data(config["data"], str(config["experiment"]["outcome"]), model_config.n_features)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _write_json(output / "run_config.json", {
        **config, "model": asdict(model_config), "loss_weights": asdict(weights), "device": str(device)
    })
    if args.stage in ("inner", "all"):
        selection = _inner(bundle, config, output, device)
    else:
        selection = json.loads((output / "inner" / "selection.json").read_text(encoding="utf-8"))
    if args.stage in ("full", "all"):
        _full(bundle, config, output, selection, device)


if __name__ == "__main__":
    main()
