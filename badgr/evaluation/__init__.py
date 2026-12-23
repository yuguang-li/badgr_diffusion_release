"""Score floor plans and camera poses against benchmark references."""

from .evaluator import (
    ScoreOptions as ScoreOptions,
    aggregate as aggregate,
    evaluate as evaluate,
    floor_stats as floor_stats,
    max_panos_per_room as max_panos_per_room,
    score as score,
    score_floor as score_floor,
    write_scores as write_scores,
)
