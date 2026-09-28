import numpy as np
import pandas as pd
import torch

from nfl_ors.data import DataBundle
from nfl_ors.losses import LossWeights
from nfl_ors.model import ModelConfig, ProteomicTransformer
from nfl_ors.train import _train_epoch, _validation_losses


def test_one_cpu_training_epoch_and_validation():
    rng = np.random.default_rng(42)
    protein = rng.normal(size=(12, 8)).astype(np.float32)
    roles = pd.DataFrame({
        "n_eid": [str(i) for i in range(12)],
        "inner_role": ["train"] * 8 + ["validation"] * 2 + ["held_out_test"] * 2,
        "dataset_role": ["development"] * 10 + ["held_out_test"] * 2,
    })
    bundle = DataBundle(protein, roles.n_eid.to_numpy(), [f"p{i}" for i in range(8)],
                        roles, np.zeros(12), np.zeros(12), np.zeros(12))
    train, valid = bundle.indices("inner")
    config = ModelConfig(n_features=8, d_model=8, nhead=2, encoder_layers=1,
                         feedforward_dim=16, latent_dim=4, dropout=0.1)
    model = ProteomicTransformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    targets = {"teacher": rng.normal(size=12).astype(np.float32),
               "connfl": rng.normal(size=12).astype(np.float32)}
    mean = protein[train].mean(axis=0)
    sd = protein[train].std(axis=0)
    before = model.score_head.weight.detach().clone()
    train_result = _train_epoch(
        model, optimizer, bundle, train, mean, sd, targets, LossWeights(),
        {"effective_batch_size": 4, "microbatch_size": 2},
        {"batch_seed": 1, "split_id": 0, "batch_stream_index": 0},
        1, torch.device("cpu"),
    )
    validation = _validation_losses(
        model, bundle, valid, mean, sd, targets, LossWeights(),
        {"microbatch_size": 2}, torch.device("cpu"),
    )
    assert np.isfinite(train_result["train_total"])
    assert np.isfinite(validation["validation_total"])
    assert not torch.equal(before, model.score_head.weight)
