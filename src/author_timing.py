"""Reconstruct the article's timing statistics from the authors' recorded runs."""

import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean, median

REFERENCE = Path(__file__).resolve().parents[1] / "reference"
POLICIES = {"OrderEnvelope": "DRO", "Emp_CVaR": "CVaR", "SAA": "SAA", "Mean": "Mean"}
INSTANCES = {
    count: [f"scale_{scale}_ins_{i}" for i in range(10)]
    for scale, count in enumerate((6, 15, 30))
}
CASES = [case for group in INSTANCES.values() for case in group]
FIRST = [group[0] for group in INSTANCES.values()]
SIZES = ("3000", "5000")


def _records(name, keys, expected):
    """Validate the exact population of an author timing extract.

    Args:
        name: CSV stem under reference/timing.
        keys: Ordered column names identifying a single run.
        expected: Iterable of all required key tuples.

    Returns:
        Run dictionaries indexed by key tuple, with numeric measurements in seconds or counts.

    Raises:
        ValueError: A run is duplicated, missing, unexpected, or has invalid measurements.
    """
    records = {}
    with (REFERENCE / "timing" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row.pop(field) for field in keys)
            values = {field: float(value) for field, value in row.items()}
            if key in records or any(not math.isfinite(v) or v <= 0 for v in values.values()):
                raise ValueError(f"Duplicate or invalid {name} run {key}")
            records[key] = values
    if records.keys() != set(expected):
        raise ValueError(f"Unexpected run coverage in {name}.csv")
    return records


def _solver_tables():
    """Aggregate the formal fixed-risk and budget timings.

    Returns:
        Lists of summary rows for Table 5(a), Table 5(b) and the iteration groups in R2.5.

    Raises:
        ValueError: Timing coverage, search counts or iteration counts are invalid.
    """
    fixed = _records("fixed_timing", ("case_id", "method", "repeat"), product(CASES, POLICIES, "012"))
    budget = _records("budget", ("case_id", "beta", "initialization"),
                      product(CASES, ("0.9", "0.95", "1.0", "1.05", "1.1"), ("cold",)))
    for key, row in budget.items():
        if row["outer_iterations"] not in (2, 3) or not all(
            row[field].is_integer() for field in ("master_threshold_checks", "threshold_checks")
        ):
            raise ValueError(f"Invalid search effort for {key}")

    fixed_times, effort, groups = [], [], []
    for services, cases in INSTANCES.items():
        # Give each instance equal weight after taking its median over three launches
        averages = {"services": services}
        for method, label in POLICIES.items():
            averages[label] = mean(
                median(fixed[case, method, repeat]["solve_seconds"] for repeat in "012") for case in cases
            )
        fixed_times.append(averages)

        # Count both searches across all iterations of each cold start
        runs = [row for (case, _, _), row in budget.items() if case in cases]
        times = [row["solve_seconds"] for row in runs]
        effort.append(dict(
            services=services, cases=len(runs), mean_seconds=mean(times), median_seconds=median(times),
            iterations=mean(row["outer_iterations"] for row in runs),
            restricted=mean(row["master_threshold_checks"] for row in runs),
            full=mean(row["threshold_checks"] for row in runs),
        ))
        for count in (2, 3):
            times = [row["solve_seconds"] for row in runs if row["outer_iterations"] == count]
            if times:
                groups.append(dict(
                    services=services, iterations=count, cases=len(times), median_seconds=median(times),
                    maximum_seconds=max(times), over_180=sum(t > 180 for t in times),
                ))
    return fixed_times, effort, groups


def _direct_times():
    """Reconstruct Supplement Table 6 timings from the measured component durations.

    Returns:
        One row per sample size and policy, averaging durations in seconds over three instances.

    Raises:
        ValueError: Coverage, shared training times or recorded totals are inconsistent.
    """
    records = _records("direct", ("case_id", "method", "n"), product(FIRST, POLICIES, SIZES))
    results = []
    for n, (method, label) in product(SIZES, POLICIES.items()):
        phases = []
        for case in FIRST:
            row = records[case, method, n]
            # All four policies use the same paths, charged once per first use
            shared = records[case, "OrderEnvelope", n]
            if any(row[k] != shared[k] for k in ("generation_seconds", "generation_store_seconds")):
                raise ValueError(f"Training times differ across policies for {case}, N={n}")
            generation = row["generation_seconds"] + row["generation_store_seconds"]
            # Integer recovery is already timed within optimization. Independent testing follows first use.
            planning = (row["input_read_seconds"] + row["calibration_seconds"] + row["risk_table_seconds"]
                        + row["optimization_including_integer_recovery_seconds"])
            evaluation = row["evaluation_seconds"]
            first_use = generation + planning + evaluation
            if abs(first_use - row["first_use_seconds"]) > 1e-9 or abs(planning - row["planning_seconds"]) > 1e-9:
                raise ValueError(f"Phase totals differ for {case}, {method}, N={n}")
            phases.append(dict(generation=generation, planning=planning, evaluation=evaluation, first_use=first_use))
        results.append(dict(n=int(n), method=label, **{k: mean(p[k] for p in phases) for k in phases[0]}))
    return results


def _write(path, rows):
    """Write a nonempty list of summary dictionaries in column order.

    Args:
        path: Destination CSV path.
        rows: Records sharing the same columns.
    """
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(output):
    """Check historical timing and search statistics independently of new solver runs.

    Writes four summaries and a comparison ledger under the paper directory.
    The author prefix keeps these reports separate from measurements on the current machine.

    Args:
        output: Run directory as a pathlib.Path. It may be empty.

    Returns:
        Counts of historical runs and checked entries, with an empty differences mapping on success.

    Raises:
        ValueError: Run coverage, phase totals or printed values fail verification.
    """
    folder = output / "paper"
    folder.mkdir(parents=True, exist_ok=True)
    fixed, effort, groups = _solver_tables()
    direct = _direct_times()
    tables = {
        "paper/fixed_risk_times.csv": fixed,
        "paper/search_effort.csv": effort,
        "paper/budget_iterations.csv": groups,
        "paper/direct_reliability_time.csv": direct,
    }
    for source, rows in tables.items():
        _write(folder / ("author_" + Path(source).name), rows)

    # Use unrounded group means when computing the relative saving
    dro = {row["n"]: row for row in direct if row["method"] == "DRO"}
    large = [row for row in groups if row["services"] == 30]
    by_scale = {row["services"]: row for row in fixed}
    policy_times = [by_scale[30][label] for label in POLICIES.values()]
    derived = dict(
        dro_15=by_scale[15]["DRO"], thirty_fastest=min(policy_times), thirty_slowest=max(policy_times),
        two_iterations=sum(row["cases"] for row in groups if row["iterations"] == 2),
        three_iterations=sum(row["cases"] for row in groups if row["iterations"] == 3),
        longest_30=max(row["maximum_seconds"] for row in large), over_180=sum(row["over_180"] for row in large),
        generation_3000=dro[3000]["generation"], generation_5000=dro[5000]["generation"],
        first_use_saving_pct=100 * (1 - dro[3000]["first_use"] / dro[5000]["first_use"]),
    )
    tables["derived"] = [derived]

    # The same register supplies the printed precision for table cells and prose
    checks = []
    with (REFERENCE / "paper/displayed_cells.csv").open(encoding="utf-8", newline="") as stream:
        for entry in csv.DictReader(stream):
            source, field = entry["source"], entry["field"]
            effort_cell = source in ("paper/search_effort.csv", "paper/budget_iterations.csv")
            iteration_total = source == "derived" and field in ("two_iterations", "three_iterations")
            if entry["rule"] != "timing" and not effort_cell and not iteration_total:
                continue
            selector = json.loads(entry["selector"])
            row, = [r for r in tables[source] if all(r[k] == v for k, v in selector.items())]
            value = row[field] * float(entry["scale"])
            matches = abs(value - float(entry["displayed"])) <= float(entry["tolerance"])
            checks.append(dict(**entry, author_value=value, matches=matches))
    timings = sum(item["rule"] == "timing" for item in checks)
    if (timings, len(checks) - timings) != (57, 13):
        raise ValueError("Expected 57 timing entries and 13 search statistics in the article register")
    _write(folder / "author_timing_checks.csv", checks)
    failures = sum(not item["matches"] for item in checks)
    if failures:
        raise ValueError(f"{failures} historical comparisons differ. See {folder / 'author_timing_checks.csv'}")
    return dict(rows=len(checks), differences={}, fixed_runs=360, budget_runs=150, direct_runs=24,
                timing_checks=timings, effort_checks=len(checks) - timings)
