"""Resident-layer placement for weight streaming (see paper/DESIGN.md)."""
from .model import (
    cycle_time,
    cycle_time_contention,
    cycle_time_exact,
    lower_bound,
    schedule,
    schedule_contention,
)
from .placements import (
    balanced,
    brute_force_optimal,
    contiguous_first,
    contiguous_last,
    gaps,
    is_balanced,
    local_search,
    local_search_steepest,
    memory_cost,
    place,
    random_placement,
)
from .theory import budget_optimal_uniform, contiguous_uniform, lb_uniform

__all__ = [
    "cycle_time",
    "cycle_time_contention",
    "cycle_time_exact",
    "lower_bound",
    "schedule",
    "schedule_contention",
    "balanced",
    "brute_force_optimal",
    "contiguous_first",
    "contiguous_last",
    "gaps",
    "is_balanced",
    "local_search",
    "local_search_steepest",
    "memory_cost",
    "place",
    "random_placement",
    "budget_optimal_uniform",
    "contiguous_uniform",
    "lb_uniform",
]
