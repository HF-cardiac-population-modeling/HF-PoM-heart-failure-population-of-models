"""
Calculate phenotype improvement and induction fractions.

"""

from math import nan
from typing import Iterable


def _as_bool(value: bool | int) -> bool:
    """Accept only Boolean or binary 0/1 phenotype values."""
    if isinstance(value, bool):
        return value
    if value == 0:
        return False
    if value == 1:
        return True
    raise ValueError("Phenotype values must be Boolean or binary 0/1 values.")


def amplitude_to_event(
    values: Iterable[float],
    threshold: float = 0.0,
) -> list[bool]:
    """Convert amplitudes to event status using value > threshold."""
    return [float(value) > threshold for value in values]


def transition_fractions(
    baseline: Iterable[bool | int],
    intervention: Iterable[bool | int],
) -> dict[str, int | float]:
    """
    Calculate phenotype improvement and induction.

    Improvement: baseline positive -> intervention negative.
    Induction:   baseline negative -> intervention positive.

    Fractions are normalized by the corresponding baseline population.
    A fraction is NaN if its denominator is zero.
    """
    baseline = [_as_bool(value) for value in baseline]
    intervention = [_as_bool(value) for value in intervention]

    if len(baseline) != len(intervention):
        raise ValueError("baseline and intervention must have equal lengths.")

    baseline_positive = sum(baseline)
    baseline_negative = len(baseline) - baseline_positive
    improved = sum(before and not after for before, after in zip(baseline, intervention))
    induced = sum(not before and after for before, after in zip(baseline, intervention))

    return {
        "baseline_positive_n": baseline_positive,
        "baseline_negative_n": baseline_negative,
        "improved_n": improved,
        "induced_n": induced,
        "improvement_fraction": (
            improved / baseline_positive if baseline_positive else nan
        ),
        "induction_fraction": (
            induced / baseline_negative if baseline_negative else nan
        ),
    }
