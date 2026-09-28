"""Training objective for the protein-only student."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class LossWeights:
    teacher: float = 1.0
    conditional_nfl: float = 0.25
    reconstruction: float = 0.05


def loss_components(
    output: dict[str, torch.Tensor],
    proteins: torch.Tensor,
    teacher_target: torch.Tensor,
    conditional_nfl_target: torch.Tensor,
    weights: LossWeights = LossWeights(),
) -> dict[str, torch.Tensor]:
    teacher = F.mse_loss(output["student_score"].float(), teacher_target.float())
    conditional_nfl = F.mse_loss(
        output["connfl_prediction"].float(), conditional_nfl_target.float()
    )
    reconstruction = F.mse_loss(output["reconstruction"].float(), proteins.float())
    total = (
        weights.teacher * teacher
        + weights.conditional_nfl * conditional_nfl
        + weights.reconstruction * reconstruction
    )
    return {
        "teacher_mse": teacher,
        "conditional_nfl_mse": conditional_nfl,
        "reconstruction_mse": reconstruction,
        "total": total,
    }
