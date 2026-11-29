"""Strictly offline independent evaluation package (NEVER imported by runtime)."""

from .scorer import aggregate_evaluations, align_numeric_unit, evaluate_episode, evaluate_episode_v2, flip_matrix

__all__ = [
    "aggregate_evaluations",
    "align_numeric_unit",
    "evaluate_episode",
    "evaluate_episode_v2",
    "flip_matrix",
]
