"""Standalone cardiac biomarker and phenotype analysis.

This module calculates the continuous biomarkers and binary phenotypes reported
in the associated cardiac population-of-models study.

Continuous outputs
------------------
- ``APD50_ms``: action-potential duration at 50% repolarization (ms)
- ``APD90_ms``: action-potential duration at 90% repolarization (ms)
- ``CaT_amplitude``: peak cytosolic Ca2+ minus diastolic Ca2+
- ``CTD90_ms``: Ca2+-transient duration to 90% recovery (ms)
- ``diastolic_Ca``: minimum cytosolic Ca2+ concentration within a beat

DAD and triggered-activity outputs
----------------------------------
- ``paced_DAD`` and ``pause_DAD``: at least one DAD detected (True/False)
- ``paced_TA`` and ``pause_TA``: at least one triggered event detected
  (True/False)
- ``DAD_any`` and ``TA_any``: event detected in either period (True/False)

Definitions used by default
---------------------------
APD
    Measured from maximum dV/dt to the first downward crossing of the selected
    repolarization threshold after the action-potential peak.

CTD90
    Measured from maximum dCa/dt to the first downward crossing of
    ``diastolic_Ca + 0.10 * CaT_amplitude`` after the calcium peak. Set
    ``ctd_start='peak'`` to measure from the calcium peak instead.

Calcium alternans
    Reproduces the source-code rule: the calcium maximum of every adjacent beat
    must alternate around the mean maximum of the analyzed beat window. This
    rule has no minimum alternans-amplitude threshold.

DAD and triggered activity
    Secondary voltage peaks are detected after repolarization to -70 mV during
    paced beats, or across the full post-pacing pause. A candidate must rise at
    least 0.4 mV above the minimum voltage of the corresponding segment and be
    a local maximum within a +/-10 ms window. Candidates separated by less than
    50 ms are merged by retaining the larger peak.

    Candidate peaks with peak voltage <= -40 mV are classified as DADs.
    Candidate peaks with peak voltage > -40 mV are classified as triggered
    activity (TA). An event is assigned to one category only.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterator, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import find_peaks

FloatArray = NDArray[np.float64]
BiomarkerResult = Dict[str, Union[float, bool]]
CTDStart = Literal["max_upstroke", "peak"]

OUTPUT_FIELDS = (
    "APD50_ms",
    "APD90_ms",
    "CaT_amplitude",
    "CTD90_ms",
    "diastolic_Ca",
    "calcium_alternans",
    "paced_DAD",
    "pause_DAD",
    "DAD_any",
    "paced_TA",
    "pause_TA",
    "TA_any",
)


def _as_1d_float(values: ArrayLike, name: str) -> FloatArray:
    """Return *values* as a finite, one-dimensional float array."""
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError(f"'{name}' must not be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"'{name}' contains NaN or infinite values.")
    return array


def _validate_sampling(dt_ms: float, samples_per_cycle: int) -> None:
    """Validate the saved-data interval and number of samples per cycle."""
    if not np.isfinite(dt_ms) or dt_ms <= 0:
        raise ValueError("'dt_ms' must be a positive finite number.")
    if not isinstance(samples_per_cycle, (int, np.integer)):
        raise TypeError("'samples_per_cycle' must be an integer.")
    if samples_per_cycle < 4:
        raise ValueError("'samples_per_cycle' must be at least 4.")


def _iter_complete_cycles(
    signal: FloatArray,
    samples_per_cycle: int,
    start_beat: int,
    end_beat: Optional[int],
) -> Iterator[Tuple[int, FloatArray]]:
    """Yield complete cycles using one-based, inclusive beat numbers."""
    if start_beat < 1:
        raise ValueError("'start_beat' is one-based and must be at least 1.")

    total_beats = signal.size // samples_per_cycle
    final_beat = total_beats if end_beat is None else min(end_beat, total_beats)

    if final_beat < start_beat:
        raise ValueError(
            "The requested beat window contains no complete pacing cycles."
        )

    for beat_number in range(start_beat, final_beat + 1):
        start = (beat_number - 1) * samples_per_cycle
        stop = start + samples_per_cycle
        yield beat_number, signal[start:stop]


def _first_downward_crossing(
    signal: FloatArray,
    threshold: float,
    start_index: int,
) -> Optional[float]:
    """Find the first downward threshold crossing with linear interpolation."""
    if start_index < 0 or start_index >= signal.size - 1:
        return None

    for index in range(start_index, signal.size - 1):
        y0 = float(signal[index])
        y1 = float(signal[index + 1])

        if y0 >= threshold and y1 <= threshold:
            if y1 == y0:
                return float(index + 1)
            fraction = (threshold - y0) / (y1 - y0)
            return float(index + fraction)

    return None


def calculate_action_potential_duration(
    voltage: ArrayLike,
    repolarization_fraction: float,
    dt_ms: float = 1.0,
) -> float:
    """Calculate APD for one beat.

    Parameters
    ----------
    voltage
        Membrane-voltage samples for one complete paced beat.
    repolarization_fraction
        Fraction of repolarization. Use 0.5 for APD50 and 0.9 for APD90.
    dt_ms
        Saved-data interval in milliseconds.

    Returns
    -------
    float
        APD in milliseconds. ``numpy.nan`` is returned when no valid
        repolarization crossing is found.
    """
    v = _as_1d_float(voltage, "voltage")

    if not 0.0 < repolarization_fraction < 1.0:
        raise ValueError("'repolarization_fraction' must be between 0 and 1.")
    if dt_ms <= 0:
        raise ValueError("'dt_ms' must be positive.")
    if v.size < 4:
        return float("nan")

    # The source analysis measures APD from the maximum voltage upstroke.
    upstroke_index = int(np.argmax(np.diff(v)))
    peak_index = int(upstroke_index + np.argmax(v[upstroke_index:]))

    minimum_voltage = float(np.min(v))
    peak_voltage = float(v[peak_index])
    amplitude = peak_voltage - minimum_voltage
    if amplitude <= 0:
        return float("nan")

    threshold = peak_voltage - repolarization_fraction * amplitude
    crossing = _first_downward_crossing(v, threshold, peak_index)

    if crossing is None or crossing <= upstroke_index:
        return float("nan")

    return float((crossing - upstroke_index) * dt_ms)


def calculate_calcium_transient_metrics(
    calcium: ArrayLike,
    dt_ms: float = 1.0,
    ctd_start: CTDStart = "max_upstroke",
) -> Dict[str, float]:
    """Calculate CaT amplitude, CTD90, and diastolic Ca2+ for one beat.

    ``CTD90_ms`` ends at the first downward crossing of
    ``diastolic_Ca + 0.10 * CaT_amplitude`` after the calcium peak.
    """
    ca = _as_1d_float(calcium, "calcium")

    if dt_ms <= 0:
        raise ValueError("'dt_ms' must be positive.")
    if ctd_start not in {"max_upstroke", "peak"}:
        raise ValueError("'ctd_start' must be 'max_upstroke' or 'peak'.")

    diastolic_ca = float(np.min(ca))
    peak_index = int(np.argmax(ca))
    peak_ca = float(ca[peak_index])
    amplitude = peak_ca - diastolic_ca

    if amplitude <= 0 or ca.size < 4:
        return {
            "CaT_amplitude": float("nan"),
            "CTD90_ms": float("nan"),
            "diastolic_Ca": diastolic_ca,
        }

    recovery_threshold = diastolic_ca + 0.10 * amplitude
    crossing = _first_downward_crossing(ca, recovery_threshold, peak_index)

    if ctd_start == "peak":
        start_index = peak_index
    elif peak_index > 0:
        start_index = int(np.argmax(np.diff(ca[: peak_index + 1])))
    else:
        start_index = 0

    ctd90 = (
        float((crossing - start_index) * dt_ms)
        if crossing is not None and crossing > start_index
        else float("nan")
    )

    return {
        "CaT_amplitude": float(amplitude),
        "CTD90_ms": ctd90,
        "diastolic_Ca": diastolic_ca,
    }


def _median_or_nan(values: Sequence[float]) -> float:
    """Return the median of finite values, or NaN if none are finite."""
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    return float(np.median(finite)) if finite.size else float("nan")


def calculate_paced_biomarkers(
    voltage: ArrayLike,
    calcium: ArrayLike,
    samples_per_cycle: int,
    dt_ms: float = 1.0,
    start_beat: int = 20,
    end_beat: Optional[int] = 50,
    ctd_start: CTDStart = "max_upstroke",
) -> Dict[str, float]:
    """Calculate median continuous biomarkers over a selected beat window."""
    _validate_sampling(dt_ms, samples_per_cycle)

    v = _as_1d_float(voltage, "voltage")
    ca = _as_1d_float(calcium, "calcium")
    if v.size != ca.size:
        raise ValueError("'voltage' and 'calcium' must have the same length.")

    voltage_cycles = dict(
        _iter_complete_cycles(v, samples_per_cycle, start_beat, end_beat)
    )
    calcium_cycles = dict(
        _iter_complete_cycles(ca, samples_per_cycle, start_beat, end_beat)
    )
    beat_numbers = sorted(set(voltage_cycles).intersection(calcium_cycles))

    if not beat_numbers:
        raise ValueError("No complete paired voltage and calcium beats were found.")

    apd50_values = []
    apd90_values = []
    cat_values = []
    ctd90_values = []
    diastolic_values = []

    for beat_number in beat_numbers:
        v_cycle = voltage_cycles[beat_number]
        ca_cycle = calcium_cycles[beat_number]

        apd50_values.append(
            calculate_action_potential_duration(v_cycle, 0.5, dt_ms)
        )
        apd90_values.append(
            calculate_action_potential_duration(v_cycle, 0.9, dt_ms)
        )

        calcium_metrics = calculate_calcium_transient_metrics(
            ca_cycle,
            dt_ms=dt_ms,
            ctd_start=ctd_start,
        )
        cat_values.append(calcium_metrics["CaT_amplitude"])
        ctd90_values.append(calcium_metrics["CTD90_ms"])
        diastolic_values.append(calcium_metrics["diastolic_Ca"])

    return {
        "APD50_ms": _median_or_nan(apd50_values),
        "APD90_ms": _median_or_nan(apd90_values),
        "CaT_amplitude": _median_or_nan(cat_values),
        "CTD90_ms": _median_or_nan(ctd90_values),
        "diastolic_Ca": _median_or_nan(diastolic_values),
    }


def detect_calcium_alternans(
    calcium: ArrayLike,
    samples_per_cycle: int,
    start_beat: int = 20,
    end_beat: Optional[int] = 50,
) -> bool:
    """Return True when Ca2+ maxima alternate on every adjacent beat.

    This exactly reproduces the source-code alternans rule. It does not impose
    a minimum alternans magnitude and may therefore be sensitive to numerical
    noise.
    """
    ca = _as_1d_float(calcium, "calcium")
    maxima = np.asarray(
        [
            float(np.max(cycle))
            for _, cycle in _iter_complete_cycles(
                ca,
                samples_per_cycle,
                start_beat,
                end_beat,
            )
        ],
        dtype=float,
    )

    if maxima.size < 2:
        return False

    deviations = maxima - float(np.mean(maxima))
    alternating_pairs = deviations[:-1] * deviations[1:] < 0.0
    return bool(np.all(alternating_pairs))


def _is_local_maximum(signal: FloatArray, index: int, radius: int) -> bool:
    """Return whether a point is maximal within a centered local window."""
    start = max(0, index - radius)
    stop = min(signal.size, index + radius + 1)
    return bool(signal[index] >= np.max(signal[start:stop]))


def _merge_nearby_peaks(
    signal: FloatArray,
    indices: Sequence[int],
    merge_distance_samples: int,
) -> NDArray[np.int64]:
    """Merge nearby candidate peaks by retaining the highest peak."""
    if not indices:
        return np.asarray([], dtype=np.int64)

    sorted_indices = sorted(int(index) for index in indices)
    groups = [[sorted_indices[0]]]

    for index in sorted_indices[1:]:
        if index - groups[-1][-1] < merge_distance_samples:
            groups[-1].append(index)
        else:
            groups.append([index])

    retained = [max(group, key=lambda index: signal[index]) for group in groups]
    return np.asarray(retained, dtype=np.int64)




def _find_secondary_peak_candidates(
    voltage: FloatArray,
    search_start: int,
    dt_ms: float,
    min_amplitude_mv: float,
    local_window_ms: float,
    merge_window_ms: float,
) -> NDArray[np.int64]:
    """Return secondary peak indices satisfying the common event criteria."""
    if search_start < 0:
        raise ValueError("'search_start' must be non-negative.")
    if search_start >= voltage.size - 2:
        return np.asarray([], dtype=np.int64)
    if min_amplitude_mv < 0:
        raise ValueError("'min_amplitude_mv' must be non-negative.")
    if local_window_ms <= 0 or merge_window_ms <= 0:
        raise ValueError("Peak-window durations must be positive.")

    baseline = float(np.min(voltage))
    minimum_peak_voltage = baseline + min_amplitude_mv
    local_radius = max(1, int(round(local_window_ms / dt_ms)))
    merge_distance = max(1, int(round(merge_window_ms / dt_ms)))

    relative_peaks, _ = find_peaks(
        voltage[search_start:],
        height=minimum_peak_voltage,
    )
    if relative_peaks.size == 0:
        return np.asarray([], dtype=np.int64)

    absolute_peaks = relative_peaks + search_start
    accepted = [
        int(index)
        for index in absolute_peaks
        if _is_local_maximum(voltage, int(index), local_radius)
    ]
    return _merge_nearby_peaks(voltage, accepted, merge_distance)


def _classify_secondary_peaks(
    voltage: FloatArray,
    candidate_indices: Sequence[int],
    ta_voltage_threshold_mv: float,
) -> Dict[str, bool]:
    """Classify secondary peaks as DAD or TA using absolute peak voltage.

    Peaks at or below ``ta_voltage_threshold_mv`` are DADs. Peaks above the
    threshold are triggered activity. An event belongs to one category only.
    """
    dad_detected = False
    ta_detected = False

    for index in np.asarray(candidate_indices, dtype=int):
        if float(voltage[index]) <= ta_voltage_threshold_mv:
            dad_detected = True
        else:
            ta_detected = True

    return {
        "DAD": bool(dad_detected),
        "TA": bool(ta_detected),
    }


def analyze_paced_events(
    voltage: ArrayLike,
    samples_per_cycle: int,
    dt_ms: float = 1.0,
    start_beat: int = 20,
    end_beat: Optional[int] = 50,
    min_amplitude_mv: float = 0.4,
    ta_voltage_threshold_mv: float = -40.0,
    repolarization_voltage_mv: float = -70.0,
    local_window_ms: float = 10.0,
    merge_window_ms: float = 50.0,
) -> Dict[str, bool]:
    """Return paced DAD and TA classifications.

    A candidate peak is classified as:
    - DAD when peak voltage <= -40 mV;
    - TA when peak voltage > -40 mV.
    """
    _validate_sampling(dt_ms, samples_per_cycle)
    v = _as_1d_float(voltage, "voltage")

    dad_detected = False
    ta_detected = False

    for _, cycle in _iter_complete_cycles(
        v,
        samples_per_cycle,
        start_beat,
        end_beat,
    ):
        ap_peak_index = int(np.argmax(cycle))
        repolarized = np.flatnonzero(
            cycle[ap_peak_index:] <= repolarization_voltage_mv
        )
        if repolarized.size == 0:
            continue

        search_start = ap_peak_index + int(repolarized[0])
        candidates = _find_secondary_peak_candidates(
            cycle,
            search_start=search_start,
            dt_ms=dt_ms,
            min_amplitude_mv=min_amplitude_mv,
            local_window_ms=local_window_ms,
            merge_window_ms=merge_window_ms,
        )
        classified = _classify_secondary_peaks(
            cycle,
            candidates,
            ta_voltage_threshold_mv=ta_voltage_threshold_mv,
        )

        dad_detected = dad_detected or classified["DAD"]
        ta_detected = ta_detected or classified["TA"]

        if dad_detected and ta_detected:
            break

    return {
        "paced_DAD": bool(dad_detected),
        "paced_TA": bool(ta_detected),
    }


def analyze_pause_events(
    pause_voltage: Optional[ArrayLike],
    dt_ms: float = 1.0,
    min_amplitude_mv: float = 0.4,
    ta_voltage_threshold_mv: float = -40.0,
    local_window_ms: float = 10.0,
    merge_window_ms: float = 50.0,
) -> Dict[str, bool]:
    """Return DAD and TA classifications during the post-pacing pause."""
    if dt_ms <= 0:
        raise ValueError("'dt_ms' must be positive.")

    if pause_voltage is None:
        return {
            "pause_DAD": False,
            "pause_TA": False,
        }

    v = _as_1d_float(pause_voltage, "pause_voltage")
    if v.size < 3:
        return {
            "pause_DAD": False,
            "pause_TA": False,
        }

    candidates = _find_secondary_peak_candidates(
        v,
        search_start=0,
        dt_ms=dt_ms,
        min_amplitude_mv=min_amplitude_mv,
        local_window_ms=local_window_ms,
        merge_window_ms=merge_window_ms,
    )
    classified = _classify_secondary_peaks(
        v,
        candidates,
        ta_voltage_threshold_mv=ta_voltage_threshold_mv,
    )

    return {
        "pause_DAD": bool(classified["DAD"]),
        "pause_TA": bool(classified["TA"]),
    }


def analyze_paced_dad(
    voltage: ArrayLike,
    samples_per_cycle: int,
    dt_ms: float = 1.0,
    start_beat: int = 20,
    end_beat: Optional[int] = 50,
    min_amplitude_mv: float = 0.4,
    ta_voltage_threshold_mv: float = -40.0,
    repolarization_voltage_mv: float = -70.0,
    local_window_ms: float = 10.0,
    merge_window_ms: float = 50.0,
) -> Dict[str, Union[float, bool]]:
    """Backward-compatible alias for :func:`analyze_paced_events`."""
    return analyze_paced_events(
        voltage=voltage,
        samples_per_cycle=samples_per_cycle,
        dt_ms=dt_ms,
        start_beat=start_beat,
        end_beat=end_beat,
        min_amplitude_mv=min_amplitude_mv,
        ta_voltage_threshold_mv=ta_voltage_threshold_mv,
        repolarization_voltage_mv=repolarization_voltage_mv,
        local_window_ms=local_window_ms,
        merge_window_ms=merge_window_ms,
    )


def analyze_pause_dad(
    pause_voltage: Optional[ArrayLike],
    dt_ms: float = 1.0,
    min_amplitude_mv: float = 0.4,
    ta_voltage_threshold_mv: float = -40.0,
    local_window_ms: float = 10.0,
    merge_window_ms: float = 50.0,
) -> Dict[str, Union[float, bool]]:
    """Backward-compatible alias for :func:`analyze_pause_events`."""
    return analyze_pause_events(
        pause_voltage=pause_voltage,
        dt_ms=dt_ms,
        min_amplitude_mv=min_amplitude_mv,
        ta_voltage_threshold_mv=ta_voltage_threshold_mv,
        local_window_ms=local_window_ms,
        merge_window_ms=merge_window_ms,
    )


def detect_paced_dad(
    voltage: ArrayLike,
    samples_per_cycle: int,
    dt_ms: float = 1.0,
    start_beat: int = 20,
    end_beat: Optional[int] = 50,
    min_amplitude_mv: float = 0.4,
    ta_voltage_threshold_mv: float = -40.0,
    repolarization_voltage_mv: float = -70.0,
    local_window_ms: float = 10.0,
    merge_window_ms: float = 50.0,
) -> bool:
    """Return only the paced-DAD Boolean."""
    return bool(
        analyze_paced_events(
            voltage=voltage,
            samples_per_cycle=samples_per_cycle,
            dt_ms=dt_ms,
            start_beat=start_beat,
            end_beat=end_beat,
            min_amplitude_mv=min_amplitude_mv,
            ta_voltage_threshold_mv=ta_voltage_threshold_mv,
            repolarization_voltage_mv=repolarization_voltage_mv,
            local_window_ms=local_window_ms,
            merge_window_ms=merge_window_ms,
        )["paced_DAD"]
    )


def detect_pause_dad(
    pause_voltage: Optional[ArrayLike],
    dt_ms: float = 1.0,
    min_amplitude_mv: float = 0.4,
    ta_voltage_threshold_mv: float = -40.0,
    local_window_ms: float = 10.0,
    merge_window_ms: float = 50.0,
) -> bool:
    """Return only the pause-DAD Boolean."""
    return bool(
        analyze_pause_events(
            pause_voltage=pause_voltage,
            dt_ms=dt_ms,
            min_amplitude_mv=min_amplitude_mv,
            ta_voltage_threshold_mv=ta_voltage_threshold_mv,
            local_window_ms=local_window_ms,
            merge_window_ms=merge_window_ms,
        )["pause_DAD"]
    )


def detect_paced_ta(
    voltage: ArrayLike,
    samples_per_cycle: int,
    dt_ms: float = 1.0,
    start_beat: int = 20,
    end_beat: Optional[int] = 50,
    min_amplitude_mv: float = 0.4,
    ta_voltage_threshold_mv: float = -40.0,
    repolarization_voltage_mv: float = -70.0,
    local_window_ms: float = 10.0,
    merge_window_ms: float = 50.0,
) -> bool:
    """Return only the paced-TA Boolean."""
    return bool(
        analyze_paced_events(
            voltage=voltage,
            samples_per_cycle=samples_per_cycle,
            dt_ms=dt_ms,
            start_beat=start_beat,
            end_beat=end_beat,
            min_amplitude_mv=min_amplitude_mv,
            ta_voltage_threshold_mv=ta_voltage_threshold_mv,
            repolarization_voltage_mv=repolarization_voltage_mv,
            local_window_ms=local_window_ms,
            merge_window_ms=merge_window_ms,
        )["paced_TA"]
    )


def detect_pause_ta(
    pause_voltage: Optional[ArrayLike],
    dt_ms: float = 1.0,
    min_amplitude_mv: float = 0.4,
    ta_voltage_threshold_mv: float = -40.0,
    local_window_ms: float = 10.0,
    merge_window_ms: float = 50.0,
) -> bool:
    """Return only the pause-TA Boolean."""
    return bool(
        analyze_pause_events(
            pause_voltage=pause_voltage,
            dt_ms=dt_ms,
            min_amplitude_mv=min_amplitude_mv,
            ta_voltage_threshold_mv=ta_voltage_threshold_mv,
            local_window_ms=local_window_ms,
            merge_window_ms=merge_window_ms,
        )["pause_TA"]
    )


def calculate_biomarkers(
    voltage: ArrayLike,
    calcium: ArrayLike,
    samples_per_cycle: int,
    dt_ms: float = 1.0,
    start_beat: int = 20,
    end_beat: Optional[int] = 50,
    pause_voltage: Optional[ArrayLike] = None,
    ctd_start: CTDStart = "max_upstroke",
    min_dad_amplitude_mv: float = 0.4,
    ta_voltage_threshold_mv: float = -40.0,
) -> BiomarkerResult:
    """Calculate continuous biomarkers and binary arrhythmogenic phenotypes.

    Secondary peaks with peak voltage <= ``ta_voltage_threshold_mv`` are DADs.
    Peaks above that voltage are classified as triggered activity.
    """
    continuous = calculate_paced_biomarkers(
        voltage=voltage,
        calcium=calcium,
        samples_per_cycle=samples_per_cycle,
        dt_ms=dt_ms,
        start_beat=start_beat,
        end_beat=end_beat,
        ctd_start=ctd_start,
    )

    calcium_alternans = detect_calcium_alternans(
        calcium=calcium,
        samples_per_cycle=samples_per_cycle,
        start_beat=start_beat,
        end_beat=end_beat,
    )
    paced_events = analyze_paced_events(
        voltage=voltage,
        samples_per_cycle=samples_per_cycle,
        dt_ms=dt_ms,
        start_beat=start_beat,
        end_beat=end_beat,
        min_amplitude_mv=min_dad_amplitude_mv,
        ta_voltage_threshold_mv=ta_voltage_threshold_mv,
    )
    pause_events = analyze_pause_events(
        pause_voltage=pause_voltage,
        dt_ms=dt_ms,
        min_amplitude_mv=min_dad_amplitude_mv,
        ta_voltage_threshold_mv=ta_voltage_threshold_mv,
    )

    paced_dad = bool(paced_events["paced_DAD"])
    pause_dad = bool(pause_events["pause_DAD"])
    paced_ta = bool(paced_events["paced_TA"])
    pause_ta = bool(pause_events["pause_TA"])

    result: BiomarkerResult = {
        **continuous,
        "calcium_alternans": bool(calcium_alternans),
        "paced_DAD": paced_dad,
        "pause_DAD": pause_dad,
        "DAD_any": bool(paced_dad or pause_dad),
        "paced_TA": paced_ta,
        "pause_TA": pause_ta,
        "TA_any": bool(paced_ta or pause_ta),
    }

    return {field: result[field] for field in OUTPUT_FIELDS}


def save_biomarkers_csv(
    result: BiomarkerResult,
    filename: Union[str, Path],
) -> None:
    """Save one biomarker-result dictionary as a one-row CSV file."""
    missing = [field for field in OUTPUT_FIELDS if field not in result]
    if missing:
        raise ValueError(f"The result is missing required fields: {missing}")

    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerow({field: result[field] for field in OUTPUT_FIELDS})


__all__ = [
    "OUTPUT_FIELDS",
    "calculate_action_potential_duration",
    "calculate_calcium_transient_metrics",
    "calculate_paced_biomarkers",
    "detect_calcium_alternans",
    "analyze_paced_events",
    "analyze_pause_events",
    "analyze_paced_dad",
    "analyze_pause_dad",
    "detect_paced_dad",
    "detect_pause_dad",
    "detect_paced_ta",
    "detect_pause_ta",
    "calculate_biomarkers",
    "save_biomarkers_csv",
]
