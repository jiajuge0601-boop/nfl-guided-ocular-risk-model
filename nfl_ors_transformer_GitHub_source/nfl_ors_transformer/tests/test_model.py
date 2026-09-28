import numpy as np
import torch

from nfl_ors.data import fit_input_scaling, fit_target_scaling
from nfl_ors.losses import LossWeights, loss_components
from nfl_ors.model import ModelConfig, ProteomicTransformer


def test_architecture_shapes_and_gradients():
    model = ProteomicTransformer(ModelConfig(n_features=12, d_model=16, nhead=4,
                                             encoder_layers=2, feedforward_dim=32,
                                             latent_dim=6, dropout=0.1))
    x = torch.randn(3, 12)
    out = model(x)
    assert out["student_score"].shape == (3,)
    assert out["connfl_prediction"].shape == (3,)
    assert out["reconstruction"].shape == (3, 12)
    loss = loss_components(out, x, torch.randn(3), torch.randn(3))
    expected = (
        loss["teacher_mse"]
        + 0.25 * loss["conditional_nfl_mse"]
        + 0.05 * loss["reconstruction_mse"]
    )
    torch.testing.assert_close(loss["total"], expected)
    loss["total"].backward()
    for name in ("identity_embedding.weight", "value_embedding.weight",
                 "transformer_encoder.layers.0.self_attn.in_proj_weight",
                 "latent_projection.weight", "score_head.weight",
                 "connfl_head.weight", "reconstruction_head.weight"):
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all()
    assert "reconstruction" not in model(x, decode=False)


def test_scaling_uses_training_participants_only():
    matrix = np.array([[0.0, 2.0], [2.0, 4.0], [100.0, 200.0]], dtype=np.float32)
    train = np.array([0, 1])
    mean, sd = fit_input_scaling(matrix, train)
    np.testing.assert_allclose(mean, [1.0, 3.0])
    np.testing.assert_allclose(sd, [1.0, 1.0])
    z, scale = fit_target_scaling(np.array([0.0, 2.0, 100.0]), train)
    np.testing.assert_allclose(z[:2], [-1.0, 1.0])
    assert scale == {"mean": 1.0, "sd": 1.0}


def test_loss_weights_are_configurable_without_changing_heads():
    model = ProteomicTransformer(ModelConfig(n_features=8, d_model=8, nhead=2,
                                             encoder_layers=1, feedforward_dim=16,
                                             latent_dim=4))
    x = torch.randn(2, 8)
    out = model(x)
    parts = loss_components(out, x, torch.zeros(2), torch.zeros(2),
                            LossWeights(teacher=1, conditional_nfl=0, reconstruction=0))
    torch.testing.assert_close(parts["total"], parts["teacher_mse"])
