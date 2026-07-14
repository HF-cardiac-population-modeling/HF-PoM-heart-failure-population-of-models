"""
Classify pacing-dependent arrhythmogenic phenotypes into subgroups.

"""

from collections.abc import Iterable, Mapping


def phenotype_state(alternans: bool, dad: bool) -> str:
    """Return the phenotype state at one pacing cycle length."""
    if alternans and dad:
        return "Both"
    if alternans:
        return "Alternans only"
    if dad:
        return "DAD only"
    return "Neither"


def classify_subgroup(states: Iterable[str]) -> str:
    """Classify one model from its phenotype states across pacing rates."""
    states = list(states)
    n_alt = states.count("Alternans only")
    n_dad = states.count("DAD only")
    n_both = states.count("Both")

    if n_alt + n_dad + n_both == 0:
        return "Robust"

    if n_both > 0 and n_both >= n_alt and n_both >= n_dad:
        return "Alternans/DAD-prone"

    if n_alt + n_both > n_dad:
        return "Alternans-prone"

    if n_dad > n_alt + n_both:
        return "DAD-prone"

    return "Mixed-transition"


def classify_case(
    alternans: Mapping[int, bool],
    dad: Mapping[int, bool],
) -> dict[str, str]:
    """
    Classify one model across pacing cycle lengths.

    Example
    -------
    >>> classify_case(
    ...     alternans={400: True, 600: True, 1000: False},
    ...     dad={400: False, 600: False, 1000: False},
    ... )
    {'state_400': 'Alternans only',
     'state_600': 'Alternans only',
     'state_1000': 'Neither',
     'subgroup': 'Alternan-prone'}
    """
    if alternans.keys() != dad.keys():
        raise ValueError("alternans and dad must contain the same pacing cycle lengths.")

    states = {
        pcl: phenotype_state(bool(alternans[pcl]), bool(dad[pcl]))
        for pcl in sorted(alternans)
    }

    return {
        **{f"state_{pcl}": state for pcl, state in states.items()},
        "subgroup": classify_subgroup(states.values()),
    }
