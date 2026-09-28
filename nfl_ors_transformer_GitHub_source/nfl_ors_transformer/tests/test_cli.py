import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def test_synthetic_end_to_end_cli():
    with tempfile.TemporaryDirectory(prefix="nfl_ors_synthetic_") as temporary:
        root = Path(temporary)
        rng = np.random.default_rng(17)
        n, p = 12, 8
        ids = [f"synthetic_{i:03d}" for i in range(n)]
        np.save(root / "proteins.npy", rng.normal(size=(n, p)).astype(np.float32))
        pd.DataFrame({"n_eid": ids}).to_csv(root / "matrix_ids.csv", index=False)
        pd.DataFrame({"workflow_column": [f"protein_{i}" for i in range(p)]}).to_csv(
            root / "protein_manifest.csv", index=False
        )
        participants = pd.DataFrame({
            "n_eid": ids,
            "dataset_role": ["development"] * 10 + ["held_out_test"] * 2,
            "inner_role": ["train"] * 8 + ["validation"] * 2 + ["held_out_test"] * 2,
            "NfL_z": rng.normal(size=n),
            "predicted_nfl": rng.normal(size=n),
            "predicted_sigma": np.ones(n),
        })
        participants["conditional_nfl"] = -(
            participants.NfL_z - participants.predicted_nfl
        )
        participants.to_csv(root / "participants.csv", index=False)
        pd.DataFrame({
            "n_eid": ids,
            "outcome": ["synthetic"] * n,
            "innertrain_clinical_lasso_lp": rng.normal(size=n),
            "clinical_lasso_lp": rng.normal(size=n),
        }).to_csv(root / "teacher_scores.csv", index=False)
        config = {
            "data": {
                "matrix_npy": "proteins.npy",
                "matrix_ids_csv": "matrix_ids.csv",
                "protein_manifest_csv": "protein_manifest.csv",
                "participants_csv": "participants.csv",
                "teacher_scores_csv": "teacher_scores.csv",
            },
            "experiment": {
                "outcome": "synthetic", "split_id": 0,
                "initialization_seed": 3, "batch_seed": 3,
                "batch_stream_index": 0,
            },
            "model": {
                "n_features": p, "d_model": 16, "nhead": 2,
                "encoder_layers": 1, "feedforward_dim": 32,
                "latent_dim": 4, "dropout": 0.1,
            },
            "training": {
                "learning_rate": 1e-4, "weight_decay": 1e-4,
                "effective_batch_size": 4, "microbatch_size": 2,
                "inference_batch_size": 2, "max_epochs": 2,
                "patience": 1, "teacher_loss_weight": 1.0,
                "conditional_nfl_loss_weight": 0.25,
                "reconstruction_loss_weight": 0.05,
            },
            "output_dir": "output",
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        repository = Path(__file__).resolve().parents[1]
        subprocess.run(
            [sys.executable, "-m", "nfl_ors.train", "--config", str(config_path),
             "--stage", "all"],
            cwd=repository, check=True,
        )
        selection = json.loads((root / "output/inner/selection.json").read_text())
        assert 1 <= selection["selected_epoch"] <= selection["last_epoch"] <= 2
        assert len(pd.read_csv(root / "output/full_development/development_scores.csv")) == 10
        assert len(pd.read_csv(root / "output/full_development/held_out_test_scores.csv")) == 2
