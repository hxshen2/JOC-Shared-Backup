"""Check the six homogeneous CTMC mean downtimes in Supplement R3.3."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

FILENAME = "homogeneous_analytic.csv"
REFERENCE = Path(__file__).resolve().parents[2] / "reference/simulation" / FILENAME
PAIRS = [(2, 21), (2, 22), (5, 46), (5, 47), (10, 84), (10, 85)]
STEP = 0.1
HORIZON = 1000.0


def analytic_row(k, level, paths, mean, std):
    """Compare a simulated grid mean with the transient binomial expectation.

    Args:
        k: Number of VNFs, each with 1,000 primary VMs.
        level: Number of shared backup VMs.
        paths: Number of independent paths for this capacity.
        mean: Sample mean of grid downtime in time units.
        std: Sample standard deviation of grid downtime in time units.

    Returns:
        dict: Setting, sample moments, expected downtime, standard error of
        the mean and signed difference in standard errors.

    Raises:
        ValueError: The sample size or moments are invalid for this comparison.
    """
    if paths != 5000 or not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError(f"Invalid homogeneous sample for K={k}, backups={level}")

    # All VMs start up. At each observation time their failure states are independent.
    failure, repair = 1 / 3000, 1 / 20
    times = STEP * np.arange(1, round(HORIZON / STEP) + 1)
    p = failure / (failure + repair) * -np.expm1(-(failure + repair) * times)
    # J must strictly exceed the backup count. Expectations add across dependent grid points.
    expected = STEP * binom.sf(level, 1000 * k + level, p).sum()
    se = std / np.sqrt(paths)
    return dict(
        K=k,
        backup_level=level,
        paths=paths,
        observed_mean=mean,
        sample_std=std,
        expected_mean_downtime=expected,
        mean_standard_error=se,
        standardized_error=(mean - expected) / se,
    )


def verify_homogeneous(output=None):
    """Recompute the archived comparison and optionally check a fresh run.

    Args:
        output: Simulation directory with the fresh CSV. Omit for archive checks.

    Returns:
        dict: Pair count, maximum absolute standardized error and empty differences.

    Raises:
        ValueError: Coverage, moments or derived values differ from the published check.
    """
    # Use the archived sample moments to reconstruct every derived column independently.
    keys = ["K", "backup_level"]
    archived = pd.read_csv(REFERENCE).sort_values(keys)
    if list(zip(archived.K, archived.backup_level)) != PAIRS:
        raise ValueError("Expected the six homogeneous R2.11 settings")
    expected = pd.DataFrame(
        analytic_row(r.K, r.backup_level, r.paths, r.observed_mean, r.sample_std)
        for r in archived.itertuples()
    ).set_index(keys)
    comparisons = {REFERENCE: archived}
    if output is not None:
        path = Path(output) / FILENAME
        comparisons[path] = pd.read_csv(path)
    for path, frame in comparisons.items():
        actual = frame.set_index(keys).sort_index()
        if not actual.index.equals(expected.index) or not actual.paths.eq(5000).all():
            raise ValueError(f"Homogeneous settings or path counts differ in {path}")
        for column in expected:
            if not np.allclose(actual[column], expected[column], atol=1e-10, rtol=0):
                raise ValueError(f"Homogeneous {column} differs in {path}")
    maximum = float(expected.standardized_error.abs().max())
    if maximum > 1.64:
        raise ValueError(f"Maximum discrepancy exceeds 1.64 standard errors: {maximum}")
    return dict(rows=len(expected), max_abs_z=maximum, differences={})


if __name__ == "__main__":
    print(json.dumps(verify_homogeneous(), indent=2))
