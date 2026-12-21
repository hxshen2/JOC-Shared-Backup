"""Reconstruct the paper's calibration and budget thresholds from integer histograms."""

import argparse
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/catalog"
NESTED_SIZES = (500, 2000, 3000, 10000, 20000, 50000, 100000)
RISK_LEVELS = (0.10, 0.05, 0.03, 0.01)
METHODS = ("OrderEnvelope", "Emp_CVaR", "SAA", "Mean")
SLA_TICKS = 500


@lru_cache(maxsize=1)
def physical_settings():
    """Return the ordered configuration/backup catalog used by the sample archive."""
    return pd.read_csv(DATA / "physical_settings.csv")


@lru_cache(maxsize=1)
def catalog_rows():
    """Map (configuration name, backup count) to the zero-based physical row ID."""
    return {
        (r.configuration_name, r.backup_level): r.catalog_row
        for r in physical_settings().itertuples(index=False)
    }


def parameters(n, epsilon):
    """Compute the integer tail size and one-sided binomial calibration cutoff.

    Args:
        n: Number of training observations for one physical setting.
        epsilon: Prescribed probability of violating the service agreement.

    Returns:
        The tail size, binomial cutoff, and coefficient on the ordered distance.
    """
    mass = n * Fraction(str(epsilon))
    if mass.denominator != 1 or not 0 < mass < n:
        raise ValueError(
            "The published calibration requires an integer tail size in (0,n)."
        )
    m = int(mass)
    # The service error budget is 5%, shared equally by its five configurations.
    accepted = np.flatnonzero(binom.cdf(np.arange(m), n, float(epsilon)) <= 0.05 / 5)
    if not len(accepted):
        raise ValueError(
            "There is no nonnegative binomial cutoff for this sample size."
        )
    b = int(accepted[-1])
    return m, b, m - b - 1


def _row_statistics(counts, n, m, coefficient):
    """Invert the discrete transport cost constraint on one exact histogram.

    Args:
        counts: Integer frequencies indexed by increasing downtime in ticks.
        n: Total mass of the training histogram.
        m: Number of observations in the policy's upper tail.
        coefficient: Multiplier on the m-th smallest distance to the unsafe set.

    Returns:
        Violation count, tick sum, tail tick sum, critical transport cost, calibrated
        radius numerator, m-th distance, raw risk threshold and attainability.
    """
    ticks = np.flatnonzero(counts)[::-1]
    frequencies = counts[ticks].astype(np.int64, copy=False)
    cumulative = np.cumsum(frequencies)
    if cumulative[-1] != n:
        raise ValueError("Training frequencies have the wrong sample count.")
    distances = np.maximum(SLA_TICKS - ticks, 0)
    cost = np.cumsum(distances * frequencies)
    cutoff = int(np.searchsorted(cumulative, m))
    excess = cumulative[cutoff] - m
    distance = int(distances[cutoff])
    tail = int(ticks[: cutoff + 1] @ frequencies[: cutoff + 1] - excess * ticks[cutoff])
    critical = int(cost[cutoff] - excess * distance)
    numerator = coefficient * distance + 1

    crossing = int(np.searchsorted(cost, numerator))
    attainable = crossing < len(cost)
    raw = 1.0
    if attainable:
        previous_cost = int(cost[crossing - 1]) if crossing else 0
        previous_mass = int(cumulative[crossing - 1]) if crossing else 0
        unit_cost = int(distances[crossing])
        whole, residual = divmod(numerator - previous_cost - 1, unit_cost)
        raw = (previous_mass + whole + (residual + 1) / unit_cost) / n
    return (
        int(counts[SLA_TICKS:].sum()),
        int(ticks @ frequencies),
        tail,
        critical,
        numerator,
        distance,
        raw,
        attainable,
    )


@lru_cache(maxsize=24)
def statistics(n=3000, batch=0, epsilon=0.05):
    """Calculate physical statistics for a published training sample and risk target.

    Args:
        n: Training sample size from the published nested chain.
        batch: Training block, numbered 0 to 2. Blocks 1 and 2 have 3,000 draws.
        epsilon: Calibration risk. The nested-size study uses 0.05.

    Returns:
        A DataFrame ordered by catalog_row with configuration/backup identifiers,
        exact tick counts, calibrated radius numerators, raw risks and sequentially
        qualified risks. The denominator of the radius in time units is 10*n.
    """
    if (
        n not in NESTED_SIZES
        or batch not in (0, 1, 2)
        or epsilon not in RISK_LEVELS
        or n != 3000
        and (batch != 0 or epsilon != 0.05)
    ):
        raise ValueError("Unregistered training block, sample size or risk level.")
    metadata = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))
    start = metadata["training_block_offsets"][batch]
    boundaries = metadata["segment_boundaries"]
    first, end = boundaries.index(start), boundaries.index(start + n)
    segments = len(boundaries) - 1
    m, _, coefficient = parameters(n, epsilon)
    records = []
    for shard in metadata["shards"]:
        if shard["start"] != len(records):
            raise ValueError("The catalog shards are missing or out of sequence.")
        with np.load(DATA / shard["file"], allow_pickle=False) as source:
            offsets = source["offsets"]
            tick_gaps = source["tick_gaps"]
            frequency = source["counts"]
        for row in range(shard["stop"] - shard["start"]):
            counts = np.zeros(metadata["horizon_ticks"] + 1, dtype=np.int64)
            for segment in range(first, end):
                i = row * segments + segment
                subset = slice(int(offsets[i]), int(offsets[i + 1]))
                ticks = np.cumsum(tick_gaps[subset], dtype=np.intp)
                counts[ticks] += frequency[subset]
            records.append(_row_statistics(counts, n, m, coefficient))
    columns = [
        "unsafe_count",
        "total_ticks",
        "tail_ticks",
        "critical_numerator",
        "q_numerator",
        "critical_distance_ticks",
        "raw_e",
        "endpoint_attainable",
    ]
    frame = pd.concat(
        [physical_settings(), pd.DataFrame(records, columns=columns)], axis=1
    )
    frame["mean_ticks"] = frame.total_ticks / n
    frame["bar_e"] = np.nan
    frame["bar_endpoint_attainable"] = False
    for _, group in frame.groupby("configuration_name", sort=False):
        descending = group.sort_values("backup_level", ascending=False).index
        frame.loc[descending, "bar_e"] = np.maximum.accumulate(
            frame.loc[descending, "raw_e"]
        )
        frame.loc[descending, "bar_endpoint_attainable"] = np.logical_and.accumulate(
            frame.loc[descending, "endpoint_attainable"].to_numpy()
        )
    return frame


@lru_cache(maxsize=64)
def calibration(n=3000, batch=0, epsilon=0.05, method="OrderEnvelope"):
    """Construct the fixed-risk eligibility table consumed by the planning solver.

    Args:
        n: Training sample size.
        batch: Zero-based training block.
        epsilon: Fixed risk level and upper-tail fraction.
        method: OrderEnvelope (DRO), Emp_CVaR, SAA or Mean.

    Returns:
        A table indexed by method, configuration_name and backup_level. It includes
        the raw and qualified compatibility flags, the method statistic used to
        break demand ties, the sample count, and the physical row identifiers.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown policy: {method}")
    frame = statistics(n, batch, epsilon).copy()
    m, b, _ = parameters(n, epsilon)
    if method == "OrderEnvelope":
        raw = frame.q_numerator <= frame.critical_numerator
        accepted = frame.bar_e <= epsilon
        statistic = frame.critical_numerator / (10 * n)
    elif method == "Emp_CVaR":
        raw = accepted = frame.tail_ticks <= SLA_TICKS * m
        statistic = frame.tail_ticks / (10 * m)
    elif method == "SAA":
        raw = accepted = frame.unsafe_count <= m
        statistic = frame.unsafe_count / n
    else:
        raw = accepted = frame.total_ticks <= SLA_TICKS * n
        statistic = frame.mean_ticks / 10
    frame = frame.assign(
        method=method,
        sample_count=n,
        epsilon=epsilon,
        compatible=accepted,
        raw_compatible=raw,
        statistic=statistic,
        binomial_threshold=b,
        theta_numerator=frame.q_numerator if method == "OrderEnvelope" else 0,
        theta_denominator=10 * n,
    )
    frame["theta"] = frame.theta_numerator / frame.theta_denominator
    return frame.set_index(["method", "configuration_name", "backup_level"])


def risk_table(case_id):
    """Build the baseline budget-risk input from samples and an instance's domains.

    Args:
        case_id: The packaged instance directory name, such as scale_0_ins_0.

    Returns:
        One row per service, configuration and backup level, in the solver's risk-table
        schema. The attained endpoint flag distinguishes a true threshold at one
        from a transport budget that exceeds the cost of moving all samples.
    """
    if Path(case_id).name != case_id:
        raise ValueError("Expected a case identifier.")
    domains = pd.read_csv(ROOT / "data/instances" / case_id / "ConfigurationSets.csv")
    base = statistics().set_index(["configuration_name", "backup_level"])
    rows = []
    for entry in domains.itertuples(index=False):
        for backup in range(1, entry.max_vm_level + 1):
            rows.append(
                (
                    entry.service_id,
                    entry.catalog_index,
                    entry.configuration_name,
                    backup,
                )
            )
    result = pd.DataFrame(
        rows,
        columns=[
            "service_id",
            "configuration_id",
            "configuration_name",
            "backup_level",
        ],
    )
    lookup = pd.MultiIndex.from_frame(result[["configuration_name", "backup_level"]])
    matched = base.loc[lookup]
    result["training_sample_count"] = 3000
    result["theta"] = matched.q_numerator.to_numpy() / 30000
    result["target"] = matched.q_numerator.to_numpy() / 10
    result["required_risk"] = matched.bar_e.to_numpy()
    result["endpoint_attainable"] = matched.bar_endpoint_attainable.to_numpy()
    result["closed_end_capped"] = (
        result.required_risk == 1
    ) & ~result.endpoint_attainable
    result["raw_required_risk"] = matched.raw_e.to_numpy()
    return result


def verify(output):
    """Check published policy statistics and budget thresholds against fixed references.

    Args:
        output: A directory for the reproduced tables and JSON check summary.

    Returns:
        Counts of checked policy cells, cases, physical settings and budget rows.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))
    for shard in metadata["shards"]:
        with (DATA / shard["file"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != shard["sha256"]:
                raise ValueError(f"Histogram hash differs for {shard['file']}")
    parameters_table = []
    for epsilon in RISK_LEVELS:
        m, b, coefficient = parameters(3000, epsilon)
        parameters_table.append(
            dict(epsilon=epsilon, m=m, b=b, coefficient=coefficient)
        )
    pd.DataFrame(parameters_table).to_csv(
        output / "calibration_parameters.csv", index=False
    )
    checks = pd.read_csv(DATA / "policy_checks.csv")
    for check in checks.itertuples(index=False):
        frame = calibration(check.n, check.batch, check.epsilon, check.method)
        # Integer numerators retain the statistic's original precision in the check.
        statistic = {
            "OrderEnvelope": "critical_numerator",
            "Emp_CVaR": "tail_ticks",
            "SAA": "unsafe_count",
            "Mean": "total_ticks",
        }[check.method]
        matrix = np.column_stack(
            (
                frame.catalog_row,
                frame.unsafe_count,
                frame.theta_numerator,
                frame.raw_compatible,
                frame.compatible,
                frame[statistic],
            )
        ).astype("<i8")
        if (
            len(matrix) != check.rows
            or hashlib.sha256(matrix.tobytes()).hexdigest() != check.sha256
        ):
            raise ValueError(
                f"Policy reference mismatch: {check.method}/{check.n}/{check.batch}/{check.epsilon}"
            )
    rows = 0
    references = sorted((DATA / "risk_thresholds").glob("*.csv"))
    if len(references) != 30:
        raise ValueError("The publication includes 30 budget threshold tables.")
    for reference in references:
        actual = risk_table(reference.stem)
        baseline = pd.read_csv(reference)
        pd.testing.assert_frame_equal(
            actual, baseline, check_exact=False, rtol=0, atol=5e-15
        )
        actual.to_csv(output / reference.name, index=False)
        rows += len(actual)
    summary = dict(
        cases=len(references),
        physical_rows=metadata["rows"],
        budget_rows=rows,
        policy_cells=len(checks),
        policy_rows=int(checks.rows.sum()),
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/calibration")
    print(verify(parser.parse_args().output))
