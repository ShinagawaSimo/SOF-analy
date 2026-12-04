"""Interpretable scoring choices for the same set of candidate pairs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreProfile:
    weights: tuple[float, ...]
    tag_feature: str = "raw_tags_score"


PROFILES = {
    "baseline": ScoreProfile((0.55, 0.35, 0.10)),
    "title-heavy": ScoreProfile((0.70, 0.25, 0.05)),
    "specific-tags": ScoreProfile((0.55, 0.35, 0.10), "specific_tags_score"),
    "cross-field": ScoreProfile((0.45, 0.25, 0.05, 0.25), "specific_tags_score"),
}
DEFAULT_SCORER = "baseline"
RANKING_WEIGHTS = (0.50, 0.16, 0.05, 0.17, 0.12)


def blend_scores(title, body, tags, cross=None, *, weights=PROFILES[DEFAULT_SCORER].weights):
    if title is None and body is None and (len(weights) == 3 or cross is None):
        return None
    evidence = ((weight, value) for weight, value in zip(weights, (title, body, tags, cross)) if value is not None)
    active = [(weight, value) for weight, value in evidence if weight]
    return sum(weight * value for weight, value in active) / sum(weight for weight, _ in active)
