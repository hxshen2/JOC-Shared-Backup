"""Compare independent simulation outputs to archived observations and printed values."""

import hashlib
import json

import numpy as np
import pandas as pd


def check_tables(output, reference, *, sampling_only=False):
    """Compare reconstructed statistics against the archived rows by key.

    Args:
        output: Directory containing simulation CSV files.
        reference: Directory with compact comparison records.
        sampling_only: Restrict the comparison to statistics recoverable from
            saved draws and replication summaries without generating new paths.

    Returns:
        dict: Row counts, checked columns, tolerances and maximum absolute errors.

    Raises:
        ValueError: Identities or numerical values disagree.
    """
    results = {}
    tables = [
        ("stopping", "stopping.csv", ["catalog_row", "repeat", "threshold"], 1e-10),
        ("convergence", "convergence.csv", ["scale", "training_prefix_count"], 1e-10),
        (
            "rates",
            "rates.csv",
            ["scale", "mttf", "mttr", "configuration_name", "backup_level"],
            1e-9,
        ),
        ("java_ctmc", "java_ctmc.csv", ["primary", "backup"], 1e-12),
        ("java_ctmc_fresh", "java_ctmc.csv", ["primary", "backup"], 1e-12),
        ("shifts", "shifts.csv.gz", ["scenario", "primary", "backup_level"], 0),
        ("holdout", "holdout.csv.gz", ["primary", "backup_level"], 0),
        (
            "heterogeneous",
            "heterogeneous.csv.gz",
            ["K", "scenario", "h", "backup_level"],
            0,
        ),
        (
            "sharing_main",
            "sharing_main_printed.csv",
            ["total_backup_level"],
            0.005000001,
        ),
        (
            "sharing_first_capacity",
            "sharing_first_capacity.csv",
            ["vnfs", "primaries_per_vnf"],
            0,
        ),
        (
            "timed_reliability",
            "timed_reliability.csv",
            ["source", "n", "method"],
            1e-12,
        ),
        ("shift_summary", "shift_summary.csv", ["scenario", "method"], 1e-12),
    ]
    if sampling_only:
        names = {"stopping", "convergence", "rates", "java_ctmc",
                 "sharing_main", "sharing_first_capacity"}
        tables = [row for row in tables if row[0] in names]
    for name, filename, keys, atol in tables:
        actual = pd.read_csv(output / f"{name}.csv").set_index(keys).sort_index()
        expected = pd.read_csv(reference / filename).set_index(keys).sort_index()
        if actual.index.has_duplicates or not actual.index.equals(expected.index):
            raise ValueError(f"Row identities differ for {name}")
        max_error = 0.0
        for col in expected:
            left = actual[col].to_numpy(dtype=float)
            right = expected[col].to_numpy(dtype=float)
            if not np.allclose(left, right, rtol=0, atol=atol, equal_nan=True):
                raise ValueError(f"{name}/{col} differs by more than {atol}")
            error = np.abs(left - right)
            if np.isfinite(error).any():
                max_error = max(max_error, float(np.nanmax(error)))
        results[name] = dict(
            rows=len(actual),
            columns=list(expected),
            max_absolute_error=max_error,
            tolerance=atol,
        )
    return results


def verify_simulation(output, reference):
    """Check all simulated data, Java transitions, policy mappings and figures.

    Args:
        output: Simulation directory from the full run.
        reference: Directory of benchmark histograms and tabular comparisons.

    Returns:
        dict: Completed validation report, also written to verification.json.

    Raises:
        ValueError: A required output is missing or differs from its benchmark.
    """
    results = check_tables(output, reference)
    with (output / "training/catalog.npy").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        digest
        != (reference / "training_catalog.sha256").read_text(encoding="ascii").strip()
    ):
        raise ValueError("Direct training CTMC paths differ from paper")
    results["training_catalog_sha256"] = digest
    order_check = json.loads(
        (output / "java/allocation_order.json").read_text(encoding="utf-8")
    )
    if (
        order_check["observations_verified"] != 3000000
        or len(order_check["rules"]) != 3
    ):
        raise ValueError("Incomplete allocation-order transition checks")
    results["allocation_order"] = order_check
    with np.load(
        reference.parents[1] / "data/simulation/sample_statistics.npz"
    ) as expected:
        for primary, level in [(600, 9), (3500, 34), (9500, 81)]:
            for arm in ("java", "ctmc"):
                key = f"{arm}_{primary}_{level}"
                frame = pd.read_csv(output / "java" / f"{key}.csv")
                counts = np.zeros(10001, dtype=np.int64)
                counts[frame.ticks] = frame["count"]
                if not np.array_equal(counts, expected[key]):
                    raise ValueError(f"Downtime frequency mismatch for {key}")
                results[key] = dict(paths=int(counts.sum()), distribution_matches=True)
    share = pd.read_csv(output / "sharing_by_capacity.csv")
    wide = share.pivot(
        index=["configuration_name", "total_backup_level"],
        columns="mechanism",
        values="mean_downtime",
    )
    if len(wide) != 61 or not (wide["Sharing"] < wide["Non-sharing"]).all():
        raise ValueError("Sharing comparison across 61 matched capacities changed")
    results["sharing_downtime_reductions"] = len(wide)
    required = [
        "heterogeneous_scenarios",
        "physical_shift_full",
        "stopping_threshold_replay",
    ]
    if any(not (output / "figures" / f"{name}.pdf").is_file() for name in required):
        raise ValueError("A physical or sampling figure is missing")
    results["figures"] = required
    if (output / "design_attachment.json").is_file():
        results["fresh_designs"] = json.loads(
            (output / "design_attachment.json").read_text(encoding="utf-8")
        )
        maps = {}
        for name, ext in [
            ("fixed_policy_tuples", "csv.gz"),
            ("timed_policy_tuples", "csv.gz"),
            ("typed_policy_levels", "csv"),
        ]:
            expected = pd.read_csv(
                reference.parents[1] / "data/simulation" / f"{name}.{ext}"
            )
            actual = pd.read_csv(output / f"{name}.csv.gz")
            columns = list(expected.columns)
            left = expected.sort_values(columns).reset_index(drop=True)
            right = actual[columns].sort_values(columns).reset_index(drop=True)
            if not left.equals(right):
                raise ValueError(
                    f"Fresh design map differs from the fixed installed policies in {name}"
                )
            maps[name] = len(actual)
        results["fresh_design_rows_verified"] = maps
    report = {"passed": True, "checks": results}
    (output / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Passed simulation checks: {', '.join(results)}",
        flush=True,
    )
    return report
