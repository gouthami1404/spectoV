"""Unified entrypoint for the trained ML Complexity Estimator."""

from __future__ import annotations

from backend.estimator.ml_estimator import (
    MLComplexityEstimator,
    get_ml_estimator,
)
from backend.schemas import ComplexityProfile


def get_v2_estimator() -> MLComplexityEstimator:
    return get_ml_estimator()


def estimate_complexity(
    query: str,
    has_image: bool = False,
    has_audio: bool = False,
) -> ComplexityProfile:
    """Predict query complexity, risk, and capability probabilities using the trained ML ensemble."""
    return get_ml_estimator().predict(query, has_image=has_image, has_audio=has_audio)
