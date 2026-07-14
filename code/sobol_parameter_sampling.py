"""
Generate scrambled Sobol samples and scale them to the parameter ranges
used in the population-of-models analysis.

The Sobol sequence is generated in the unit hypercube [0, 1]^12.
Each dimension is subsequently mapped to the prescribed range of one
model parameter.

Parameter order
---------------
0.  k_RyR
1.  v_up
2.  phi
3.  k_coup
4.  k_Ks
5.  k_Kr
6.  k_to_f
7.  k_K1
8.  k_NCX
9.  k_Na
10. k_NaK
11. k_LCC
"""

from pathlib import Path
from typing import Optional, Union

import numpy as np
from numpy.typing import NDArray
from scipy.stats.qmc import Sobol, discrepancy


# Parameter names are listed in the same order as the Sobol dimensions.
PARAMETER_NAMES = (
    "k_RyR",
    "v_up",
    "k_coup",
    "phi",
    "k_Ks",
    "k_Kr",
    "k_to_f",
    "k_K1",
    "k_NCX",
    "k_Na",
    "k_NaK",
    "k_LCC",
)

# Lower and upper bounds used to map Sobol samples from [0, 1]
# to the corresponding model-parameter ranges.
PARAMETER_BOUNDS = np.array(
    [
        [0.5, 2.0],                      # k_RyR
        [0.3 * (1.0 - 0.3),             # v_up: 0.21
         0.3 * (1.0 + 0.3)],            #       0.39
        [0.0, 0.2],                      # phi
        [0.7 * (1.0 - 0.3),             # k_coup: 0.49
         0.7 * (1.0 + 0.3)],            #      0.91
        [0.5, 2.0],                      # k_Ks
        [0.5, 2.0],                      # k_Kr
        [0.5, 2.0],                      # k_to_f
        [0.5, 2.0],                      # k_K1
        [0.5, 2.0],                      # k_NCX
        [0.5, 2.0],                      # k_Na
        [0.5, 2.0],                      # k_NaK
        [0.5, 2.0],                      # k_LCC
    ],
    dtype=float,
)


def generate_sobol_samples(
    filename: Optional[Union[str, Path]] = None,
    d: int = 12,
    m: int = 9,
    extra: int = 0,
    seed: Optional[int] = 55868,
    seed_max: int = 65536,
) -> NDArray[np.float64]:
    """
    Generate scrambled Sobol samples in the unit hypercube.

    Parameters
    ----------
    filename
        Optional output filename. If provided, the unscaled Sobol
        samples are saved as a comma-separated text file. If omitted,
        the samples are returned without being written to disk.

    d
        Dimensionality of the Sobol sequence. The default is 12,
        corresponding to the 12 model parameters defined in
        ``PARAMETER_NAMES``.

    m
        Base-2 exponent controlling the number of primary samples.
        The primary sample size is ``2**m``. For example, ``m=9``
        generates 512 samples.

    extra
        Number of additional Sobol points appended to the primary
        sample set. The default is zero.

        Sobol sequences have their strongest balance properties when
        the total number of samples is a power of two. Therefore,
        ``extra=0`` is recommended unless additional points are
        specifically required.

    seed
        Seed used to scramble the Sobol sequence.

        The default seed, 55868, was selected by minimizing the
        mixture discrepancy among seeds from 0 to 65535.

        If ``seed=None``, all candidate seeds from 0 to
        ``seed_max - 1`` are evaluated, and the seed producing the
        lowest mixture discrepancy is selected.

    seed_max
        Exclusive upper limit of the seed search when ``seed=None``.

    Returns
    -------
    numpy.ndarray
        Array with shape ``(2**m + extra, d)``. Each value lies in
        the interval [0, 1].

    Notes
    -----
    Searching for the optimal seed can be computationally expensive.
    For reproducibility of the published analysis, use the fixed seed
    reported in the manuscript or repository.
    """
    if d <= 0:
        raise ValueError("'d' must be a positive integer.")

    if m < 0:
        raise ValueError("'m' must be a non-negative integer.")

    if extra < 0:
        raise ValueError("'extra' must be a non-negative integer.")

    if seed_max <= 0:
        raise ValueError("'seed_max' must be a positive integer.")

    selected_seed = seed

    # Search for the scrambled sequence with the lowest mixture
    # discrepancy when no fixed seed is supplied.
    if seed is None:
        minimum_discrepancy = np.inf

        for candidate_seed in range(seed_max):
            candidate_sampler = Sobol(
                d=d,
                scramble=True,
                seed=candidate_seed,
            )

            # A power-of-two sample size preserves the balance
            # properties of the Sobol sequence during seed selection.
            candidate_sample = candidate_sampler.random_base2(m=m)

            candidate_discrepancy = discrepancy(
                candidate_sample,
                method="MD",
            )

            if candidate_discrepancy < minimum_discrepancy:
                selected_seed = candidate_seed
                minimum_discrepancy = candidate_discrepancy

        print(
            f"Selected seed: {selected_seed} "
            f"(0 <= seed < {seed_max}); "
            f"mixture discrepancy: {minimum_discrepancy:.16g}"
        )

    sampler = Sobol(
        d=d,
        scramble=True,
        seed=selected_seed,
    )

    if extra == 0:
        # random_base2 is preferred when the sample size is exactly 2**m.
        samples = sampler.random_base2(m=m)
    else:
        total_samples = 2**m + extra

        # An arbitrary sample count is allowed, although the strongest
        # balance properties occur for power-of-two sample sizes.
        samples = sampler.random(n=total_samples)

    if filename is not None:
        output_path = Path(filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        np.savetxt(
            output_path,
            samples,
            delimiter=",",
            fmt="%.18e",
        )

    return samples


def scale_sobol_parameters(
    sobol_samples: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Scale unit-hypercube Sobol samples to model-parameter ranges.

    Parameters
    ----------
    sobol_samples
        Two-dimensional array with shape ``(N, 12)``. Each row
        represents one model, and each column represents one Sobol
        dimension. All values must lie in the interval [0, 1].

    Returns
    -------
    numpy.ndarray
        Array with shape ``(N, 12)`` containing the scaled model
        parameters in the following order:

        0.  k_RyR   : [0.50, 2.00]
        1.  v_up    : [0.21, 0.39]
        2.  k_coup  : [0.00, 0.20]
        3.  phi     : [0.49, 0.91]
        4.  k_Ks    : [0.50, 2.00]
        5.  k_Kr    : [0.50, 2.00]
        6.  k_to_f  : [0.50, 2.00]
        7.  k_K1    : [0.50, 2.00]
        8.  k_NCX   : [0.50, 2.00]
        9.  k_Na    : [0.50, 2.00]
        10. k_NaK   : [0.50, 2.00]
        11. k_LCC   : [0.50, 2.00]

    Raises
    ------
    ValueError
        If the input is not a two-dimensional array with 12 columns,
        or if any value lies outside [0, 1].
    """
    samples = np.asarray(sobol_samples, dtype=float)

    expected_dimension = len(PARAMETER_NAMES)

    if samples.ndim != 2:
        raise ValueError(
            "'sobol_samples' must be a two-dimensional array."
        )

    if samples.shape[1] != expected_dimension:
        raise ValueError(
            f"Expected {expected_dimension} Sobol dimensions, "
            f"but received {samples.shape[1]}."
        )

    if not np.all(np.isfinite(samples)):
        raise ValueError(
            "'sobol_samples' contains NaN or infinite values."
        )

    if np.any((samples < 0.0) | (samples > 1.0)):
        raise ValueError(
            "All Sobol sample values must lie in the interval [0, 1]."
        )

    lower_bounds = PARAMETER_BOUNDS[:, 0]
    upper_bounds = PARAMETER_BOUNDS[:, 1]

    # Apply a linear transformation from [0, 1] to each parameter's
    # prescribed lower and upper bounds.
    scaled_parameters = (
        lower_bounds
        + samples * (upper_bounds - lower_bounds)
    )

    return scaled_parameters