"""Check portfolio evaluations, numerical figure data and the retained allocation."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"
PORTFOLIO_KEYS = ["family", "case_id", "epsilon", "n", "batch", "method"]
PANEL_SIZE = 2000


def compare(expected, actual, keys, tolerances):
    """Require identical keys and row counts; retain the first failing keys for each field."""
    left = expected.set_index(keys).sort_index()
    right = actual.set_index(keys).sort_index()
    if not left.index.is_unique or not right.index.is_unique or not left.index.equals(right.index):
        raise ValueError(f"Coverage differs: {len(left)} reference and {len(right)} result rows for {keys}.")
    failures = {}
    for col,tolerance in tolerances.items():
        if tolerance is None:
            equal = left[col].eq(right[col]).to_numpy()
        else:
            equal = np.isclose(left[col],right[col],rtol=0,atol=tolerance,equal_nan=False)
        if not np.all(equal):
            bad = ~equal
            failures[col] = dict(count=int(bad.sum()),examples=[str(k) for k in left.index[bad][:8]])
            if tolerance is not None:
                failures[col]["maximum_absolute_error"] = float((left[col]-right[col]).abs().max())
    return dict(rows=len(left),fields=len(tolerances),differences=failures)


def _cost_key(row, method):
    """Recover the saved design name for a policy at the row's evaluation target.

    Args:
        row: Reference record with case_id, n, batch and epsilon.
        method: Policy whose portfolio costs are needed.

    Returns:
        The design filename stem used as an NPZ key.
    """
    # Mean shares one design across targets. Nested and sweep rows can also share a design.
    percent = 5 if method == "Mean" else round(100 * row.epsilon)
    return f"{method}_n{row.n}_b{row.batch}_eps{percent:03d}_{row.case_id}"


def _read_costs(path, keys):
    """Read exactly one ordered cost vector per distinct design for a case.

    Args:
        path: Case NPZ file.
        keys: Set of design names required by the reference schedule.

    Returns:
        Mapping from design names to positive, finite float64 vectors.

    Raises:
        ValueError: The file is unreadable or has unexpected members or invalid costs.
    """
    costs = {}
    try:
        with ZipFile(path) as archive:
            # Inspect raw names because dictionary access can hide duplicate members.
            if sorted(archive.namelist()) != sorted(f"{key}.npy" for key in keys):
                raise ValueError("Missing, extra or duplicate design arrays")
            for key in keys:
                with archive.open(f"{key}.npy") as stream:
                    vector = np.lib.format.read_array(stream, allow_pickle=False)
                    if (vector.shape != (PANEL_SIZE,) or vector.dtype.kind != "f" or vector.itemsize != 8
                            or not np.isfinite(vector).all() or np.any(vector <= 0) or stream.read(1)):
                        raise ValueError(f"Invalid portfolio costs for {key}")
                    costs[key] = vector
    except (BadZipFile, OSError, EOFError, ValueError, RuntimeError, ZlibError) as error:
        raise ValueError(f"Cannot verify {path}. {error}") from error
    return costs


def _check_cost_arrays(folder, frames, target, direct):
    """Recompute the ordered cost digests, means and paired premiums for every record.

    Args:
        folder: Evaluation directory for one training source.
        frames: Case IDs mapped to generated tables with PORTFOLIO_KEYS, panels,
            cost_digest, robust_cost, realized_cost and paired_realized.
        target: Reference table with the same keys and costs. Only the archive
            reference contains independent ordered cost digests.
        direct: Whether the designs use direct simulation.

    Returns:
        Counts of checked files, distinct vectors and evaluation records.

    Raises:
        ValueError: File coverage, a cost vector or a comparison fails.
    """
    if {p.stem for p in folder.glob("*.npz")} != set(frames):
        raise ValueError(f"Missing or unexpected case NPZ files in {folder}")
    vectors = 0
    for case, frame in frames.items():
        # The caller has checked key uniqueness and coverage across cases.
        expected = target.loc[target.case_id.eq(case)].sort_values(PORTFOLIO_KEYS)
        if len(frame) != len(expected) or not frame.case_id.eq(case).all() or not frame.panels.eq(PANEL_SIZE).all():
            raise ValueError(f"Incorrect case or portfolio count in {folder / (case + '.csv')}")
        keys = {_cost_key(row, row.method) for row in expected.itertuples()}
        costs = _read_costs(folder / f"{case}.npz", keys)
        vectors += len(costs)
        # Reproduce the writer's ordered, little-endian integer encoding in millionths.
        digests = {key: hashlib.sha256(np.rint(cost * 1e6).astype("<i8").tobytes()).hexdigest()
                   for key, cost in costs.items()}
        actual = frame.sort_values(PORTFOLIO_KEYS)
        for ref, row in zip(expected.itertuples(), actual.itertuples(), strict=True):
            key = _cost_key(ref, ref.method)
            if digests[key] != row.cost_digest or (not direct and digests[key] != ref.cost_digest):
                raise ValueError(f"Ordered cost digest differs for {folder.name}/{key}")
            cost = costs[key]
            # Match portfolios before averaging. Mean still uses the target's own CVaR comparator.
            paired = np.mean(cost / costs[_cost_key(ref, "Emp_CVaR")] - 1)
            for record in (row, ref):
                if (cost.max() > record.robust_cost + 1e-6
                        or not np.isclose(cost.mean(), record.realized_cost, atol=1e-6, rtol=0)
                        or not np.isclose(paired, record.paired_realized, atol=1e-12, rtol=0)):
                    raise ValueError(f"Portfolio cost or paired premium differs for {folder.name}/{key}")
    return dict(rows=len(target), files=len(frames), vectors=vectors, panels_per_vector=PANEL_SIZE,
                reference_digest_rows=0 if direct else len(target), differences={})


def _portfolio_checks(output, target, direct):
    """Compare portfolio records and vectors, retaining failures for the verification report.

    Args:
        output: Results directory of a full replication.
        target: Reference records with PORTFOLIO_KEYS, robust_cost, realized_cost
            and paired_realized. Archive records also supply panels, paired_design,
            mean_confidence, minimum_confidence, mean_failed, maximum_failed,
            panel_maximum_mean, cost_digest and count_digest.
        direct: Whether to check the three cases trained by direct simulation.

    Returns:
        Report entries for the CSV comparison and, if the keys match, array validation.
    """
    source = "direct" if direct else "archive"
    folder = output / "evaluation" / source
    cases = [f"scale_{s}_ins_{i}" for s in range(3) for i in range(1 if direct else 10)]
    cols = dict(robust_cost=1e-6, realized_cost=1e-6, paired_realized=1e-12)
    if not direct:
        cols.update(panels=0, paired_design=1e-12, mean_confidence=1e-12, minimum_confidence=1e-12,
                    mean_failed=1e-12, maximum_failed=1e-12, panel_maximum_mean=1e-12,
                    cost_digest=None, count_digest=None)

    # Keep the failed stage in the JSON report even when a case file cannot be read.
    checks = {}
    stage = "direct_portfolios" if direct else "common_portfolios"
    try:
        frames = {case: pd.read_csv(folder / f"{case}.csv") for case in cases}
        actual = pd.concat(frames.values(), ignore_index=True)
        checks[stage] = compare(target, actual, PORTFOLIO_KEYS, cols)
        stage = f"{source}_cost_arrays"
        checks[stage] = _check_cost_arrays(folder, frames, target, direct)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
        checks[stage] = dict(differences={"error": str(error)})
    return checks


def verify(output, part):
    checks = {}
    if part == "all":
        figures = ("budget_frontier", "network_settings", "shared_allocation",
                   "nested_sample_size", "site_choices_decomposed")
        for name in figures:
            path = output/"paper"/(name + ".pdf")
            with path.open("rb") as stream:
                if stream.read(5) != b"%PDF-" or path.stat().st_size < 256:
                    raise ValueError(f"Missing or invalid numerical plot: {path}")
        checks["paper_figures"] = dict(rows=len(figures),differences={})
        from .site_choices import verify as verify_sites
        from .author_timing import check as historical_times
        sites = verify_sites(output)
        checks["site_and_floor_comparisons"] = dict(**sites, differences={})
        checks["author_timings"] = historical_times(output)
        inputs = sorted((ROOT/"data/catalog/risk_thresholds").glob("*.csv"))
        if len(inputs) != 30:
            raise ValueError("Expected the 30 baseline calibration cases.")
        count = 0
        for path in inputs:
            target = pd.read_csv(path)
            actual = pd.read_csv(output/"calibration"/path.name)
            pd.testing.assert_frame_equal(actual, target, check_exact=False, atol=5e-15, rtol=0)
            count += len(actual)
        checks["risk_thresholds"] = dict(rows=count, cases=len(inputs), differences={})
        attachment = json.loads((output/"simulation/design_attachment.json").read_bytes())
        if any(attachment.get(key) != value for key,value in {"fixed":270,"direct":24,"archived":12}.items()):
            raise ValueError("Independent physical results must be attached to the newly solved designs.")
    if part in ("panels","all"):
        target = pd.read_csv(REFERENCE/"portfolio_checks.csv.gz")
        checks.update(_portfolio_checks(output, target, direct=False))
        figure = "nested_sample_size"
        expected = pd.read_csv(REFERENCE/f"figures/{figure}.csv")
        maxima = (target.loc[target.family.eq("nested")]
                  .groupby(["n", "method"], as_index=False).maximum_failed.max()
                  .rename(columns={"maximum_failed":"max_failed"}))
        maxima["method"] = maxima.method.replace({"OrderEnvelope":"DRO", "Emp_CVaR":"CVaR"})
        expected = expected.merge(maxima, on=["n","method"], validate="one_to_one", how="outer")
        if len(expected) != 21 or expected.isna().any().any():
            raise ValueError("Incomplete nested sample references")
        new = pd.read_csv(output/f"paper/{figure}.csv")
        checks[figure] = compare(expected,new,["n","method"],dict(minimum_sla=1e-12,mean_realized=1e-6,
            paired_realized=1e-12,robust_cost=1e-6,max_failed=1e-12))
    if part in ("direct","all"):
        target = pd.read_csv(REFERENCE/"direct_portfolio_checks.csv").rename(columns={
            "mean_actual_cost":"realized_cost","paired_actual_cost_premium_vs_CVaR":"paired_realized"})
        # The direct study fixes one risk target and one batch for both sample sizes.
        target = target.assign(family="direct", epsilon=.05, batch=0)
        checks.update(_portfolio_checks(output, target, direct=True))
    if part in ("network","all"):
        name = "allocation_edges"
        expected = pd.read_csv(REFERENCE/f"figures/{name}.csv")
        actual = pd.read_csv(output/f"paper/{name}.csv")
        checks[name] = compare(expected,actual,["setting","facility","service"],
            {k:0 for k in ["quantity","configuration","facility_x","facility_y","service_x","service_y"]})
        if part=="all" or (output/"planning/baseline_budget/budget/scale_0_ins_0/b1.00/reference.json").exists():
            def load(path):
                return json.loads((output/path).read_bytes())
            budget = load("planning/baseline_budget/budget/scale_0_ins_0/b1.00/reference.json")
            fixed = load("planning/network/network/D5.json")
            def flow(d):
                return sorted((r["i"],r["s"],r["value"]) for r in d["allocation"])
            equal = flow(budget)==flow(fixed) and all(budget[k]==fixed[k] for k in ("facilities","spot","worst_scenario"))
            checks["shared_allocation"] = dict(rows=len(flow(fixed)),differences={} if equal else {"retained_allocation":"changed"})
    if part in ("budget","all"):
        name = "budget_frontier"
        expected = pd.read_csv(REFERENCE/f"figures/{name}.csv")
        actual = pd.read_csv(output/f"paper/{name}.csv")
        checks[name] = compare(expected,actual,["case_id","beta"],dict(risk=1e-12))
    summary = dict(passed=all(not row["differences"] for row in checks.values()),checks=checks)
    folder = output/"verification"
    folder.mkdir(exist_ok=True,parents=True)
    target = folder/f"portfolio_figures_{part}.json"
    target.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(target, "PASS" if summary["passed"] else "DIFFERENCES",flush=True)
    if not summary["passed"]:
        raise ValueError(json.dumps(checks,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=["panels","direct","network","budget","all"],nargs="?",default="all")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs")
    args=parser.parse_args()
    verify(args.output.resolve(),args.part)

