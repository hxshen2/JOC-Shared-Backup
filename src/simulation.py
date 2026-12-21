"""Reproduce the fixed-path CTMC, historical sampling and physical-risk studies."""

import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import get_num_threads
from scipy.stats import beta

from .physical.analytic import FILENAME as ANALYTIC_FILE
from .physical.analytic import HORIZON, STEP, analytic_row, verify_homogeneous
from .physical.homogeneous_simulator import coupled_paths, configure_threads
from .physical.typed_simulator import typed_paths

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/simulation"
REFERENCE = ROOT / "reference/simulation"


def load_manifest(filename):
    with gzip.open(DATA / filename, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def generate(spec, n, offset):
    """Generate the registered joint stream for all original capacity levels.

    A nested backup pool shares component streams across levels. Simulating only
    the capacities subsequently selected by the policies would change the draws.
    """
    levels = np.asarray(spec["levels"], dtype=np.int32)
    args = (HORIZON, STEP, n, np.uint64(spec["seed"]), offset)
    if spec["kind"] == "homogeneous":
        return coupled_paths(
            spec["primary"], levels, spec["failure_rate"], spec["repair_rate"], *args
        )
    return typed_paths(
        np.asarray(spec["primaries"], dtype=np.int32),
        levels,
        np.asarray(spec["failure_rates"]),
        np.asarray(spec["repair_rates"]),
        1 / 3000,
        1 / 20,
        *args,
    )


def warmup():
    """Compile both kernels before measuring the registered simulation phases."""
    coupled_paths(
        2, np.array([1], dtype=np.int32), 0.01, 0.1, 1.0, 0.1, 1, np.uint64(1), 0
    )
    typed_paths(
        np.array([2, 2], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0.01, 0.02]),
        np.array([0.1, 0.2]),
        0.01,
        0.1,
        1.0,
        0.1,
        1,
        np.uint64(1),
        0,
    )


def training(output, protocol):
    """Generate the 3,000/5,000 nested direct-CTMC training inputs for R2.9."""
    folder = output / "training"
    folder.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_csv(DATA / "training_catalog.csv.gz")
    entries = [
        entry for entry in protocol["observations"] if entry["study"] == "training"
    ]
    # The global catalog row is shared with the archive policies. Only entries
    # available to the three timed instances receive direct training samples.
    raw = np.lib.format.open_memmap(
        folder / "catalog.npy", mode="w+", dtype=np.int16, shape=(4788, 5000)
    )
    raw[:] = -1
    times = []
    block_path = folder / "generation_block.npz"
    try:
        for entry in entries:
            spec = protocol["jobs"][entry["job"]]
            primary = spec["primary"]
            rows = catalog[catalog.primary.eq(primary)]
            columns = np.searchsorted(spec["levels"], rows.backup_level)
            if not np.array_equal(
                np.asarray(spec["levels"])[columns], rows.backup_level
            ):
                raise ValueError(f"Missing level for primary population {primary}")
            elapsed, stored = 0.0, 0.0
            for start in range(0, 5000, 1000):
                began = time.perf_counter()
                ticks, continuous, terminal, events = generate(spec, 1000, start)
                elapsed += time.perf_counter() - began
                began = time.perf_counter()
                np.savez_compressed(
                    block_path,
                    ticks=ticks,
                    continuous=continuous,
                    terminal=terminal,
                    events=events,
                    levels=np.asarray(spec["levels"], dtype=np.int32),
                    path_offset=start,
                    seed=np.uint64(spec["seed"]),
                )
                stored += time.perf_counter() - began
                raw[rows.catalog_row, start : start + 1000] = ticks[:, columns].T
                if start + 1000 in (3000, 5000):
                    times.append(
                        dict(
                            primary=primary,
                            n=start + 1000,
                            generation_seconds=elapsed,
                            store_seconds=stored,
                        )
                    )
    finally:
        block_path.unlink(missing_ok=True)
    raw.flush()
    del raw
    pd.DataFrame(times).to_csv(folder / "times.csv", index=False)


def intervals(frame, family):
    k, n = frame.unsafe.to_numpy(), frame.paths.to_numpy()
    alpha = 0.05 / (2 * family)
    frame["p"] = k / n
    frame["lower"] = np.where(k == 0, 0.0, beta.ppf(alpha, k, n - k + 1))
    frame["upper"] = np.where(k == n, 1.0, beta.ppf(1 - alpha, k + 1, n - k))
    return frame


def physical(output, protocol):
    """Simulate the joint settings, binomial intervals and R3.3 downtime means."""
    # Rebuilding fixed-design summaries resets the previous planning association.
    (output / "design_attachment.json").unlink(missing_ok=True)
    groups = {}
    for entry in protocol["observations"]:
        if entry["study"] != "training":
            groups.setdefault(entry["job"], []).append(entry)
    records = {key: [] for key in ("shifts", "holdout", "heterogeneous")}
    homogeneous = []
    for index, (job, entries) in enumerate(groups.items(), 1):
        spec = protocol["jobs"][job]
        ticks = generate(spec, spec["paths"], 0)[0]
        counts = (ticks >= 500).sum(axis=0)
        for entry in entries:
            study = entry["study"]
            for level in entry["levels"]:
                column = spec["levels"].index(level)
                r = dict(
                    backup_level=level,
                    paths=len(ticks),
                    unsafe=int(counts[column]),
                )
                if study == "heterogeneous":
                    scenario, h = entry["scenario"].split("_h")
                    r.update(K=len(spec["primaries"]), scenario=scenario, h=float(h))
                    if scenario == "baseline" and float(h) == 0:
                        # Use each path's grid downtime from the same stream as the R2.11 risk estimate.
                        downtime = STEP * ticks[:, column]
                        homogeneous.append(
                            analytic_row(
                                r["K"], level, len(ticks), downtime.mean(), downtime.std(ddof=1)
                            )
                        )
                else:
                    r["primary"] = spec["primary"]
                    if study == "shifts":
                        r["scenario"] = entry["scenario"]
                records[study].append(r)
        if index % 100 == 0:
            print(f"Physical CTMC streams {index}/{len(groups)}", flush=True)
    for study, rows in records.items():
        frame = pd.DataFrame(rows)
        keys = [c for c in frame.columns if c not in ("unsafe", "paths")]
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate physical setting in {study}")
        family = 1 if study == "heterogeneous" else len(frame)
        intervals(frame, family).to_csv(output / f"{study}.csv", index=False)
    pd.DataFrame(homogeneous).sort_values(["K", "backup_level"]).to_csv(
        output / ANALYTIC_FILE, index=False
    )
    physical_summaries(output)


def physical_summaries(output, fixed=None, direct=None, typed=None):
    """Attach a fixed design's capacities to its newly simulated physical risks.

    The shipped tuple maps identify the policies held fixed in the paper. A
    fresh optimization can supply DataFrames with the same columns here.
    """
    if fixed is None:
        fixed = pd.read_csv(DATA / "fixed_policy_tuples.csv.gz")
    if direct is None:
        direct = pd.read_csv(DATA / "timed_policy_tuples.csv.gz")
    if typed is None:
        typed = pd.read_csv(DATA / "typed_policy_levels.csv")
    shift = pd.read_csv(output / "shifts.csv")
    levels = fixed[["method", "primary", "backup_level"]].drop_duplicates()
    matched = levels.merge(
        shift, on=["primary", "backup_level"], how="left", validate="many_to_many"
    )
    if matched.p.isna().any() or len(matched) != len(levels) * shift.scenario.nunique():
        raise ValueError("Missing physical stress estimates for installed capacities")
    matched.groupby(["scenario", "method"], as_index=False)[
        ["p", "lower", "upper"]
    ].max().to_csv(output / "shift_summary.csv", index=False)
    holdout = pd.read_csv(output / "holdout.csv")
    n3 = direct.merge(
        holdout, on=["primary", "backup_level"], how="left", validate="many_to_one"
    )
    if n3.p.isna().any():
        raise ValueError("Missing independent CTMC risk for a timed design")
    n3.groupby(["source", "n", "method"], as_index=False)[
        ["p", "lower", "upper"]
    ].max().to_csv(output / "timed_reliability.csv", index=False)
    typed_risks = pd.read_csv(output / "heterogeneous.csv")
    rows = typed.merge(
        typed_risks, on=["K", "backup_level"], how="left", validate="many_to_many"
    )
    if rows.p.isna().any() or len(rows) != 7 * len(typed):
        raise ValueError("Missing heterogeneous physical risk")
    rows.to_csv(output / "typed_summary.csv", index=False)
    from .physical.figures import physical_figures

    physical_figures(output)


def verify(output):
    """Verify all simulation outputs, including the six R3.3 mean comparisons.

    Args:
        output: Directory containing the simulation products.

    Returns:
        dict: Combined checks also saved in verification.json.

    Raises:
        ValueError: A simulation check fails.
    """
    from .physical.checks import verify_simulation

    homogeneous = verify_homogeneous(output)
    report = verify_simulation(output, REFERENCE)
    report["checks"]["homogeneous_analytic"] = homogeneous
    (output / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def attach(output):
    """Use newly solved baseline and direct designs in the physical comparisons."""
    physical_catalog = pd.read_csv(
        ROOT / "data/catalog/physical_settings.csv"
    ).set_index("catalog_row")
    counts = {"fixed": 0, "direct": 0, "archived": 0}
    direct, fixed, typed = [], [], []
    planning = output.parent / "planning"
    for source, folder in [("archived_Java", "designs"), ("direct_CTMC", "direct")]:
        for path in sorted((planning / folder).glob("*.json")):
            d = json.loads(path.read_text(encoding="utf-8"))
            if d["epsilon"] != 0.05 or (source == "archived_Java" and d["n"] != 3000):
                continue
            study = d["method"]
            is_fixed = source == "archived_Java" and study in (
                "OrderEnvelope",
                "Emp_CVaR",
                "SAA",
            )
            is_timed = d["batch"] == 0 and d["case_id"] in [
                f"scale_{i}_ins_0" for i in range(3)
            ]
            if not (is_fixed or is_timed):
                continue
            counts["fixed"] += int(is_fixed)
            if is_timed:
                counts["direct" if source == "direct_CTMC" else "archived"] += 1
            for r in d["pair_rules"]:
                info = physical_catalog.loc[r["catalog_row"]]
                level = r["level"]
                if (
                    info.backup_level != level
                    or info.configuration_name != r["config_name"]
                ):
                    raise ValueError(f"Catalog lookup mismatch in {path.name}")
                common = dict(
                    case_id=d["case_id"],
                    method=study,
                    service=r["s"],
                    configuration=r["c"],
                    catalog_row=r["catalog_row"],
                    primary=int(info.primary),
                    backup_level=level,
                )
                if is_fixed:
                    fixed.append(dict(**common, batch=d["batch"]))
                    for k in (2, 5, 10):
                        if (
                            info.configuration_name
                            == "m" + str(k) + "n[" + " ".join(["1000"] * k) + "]"
                        ):
                            typed.append(dict(K=k, method=study, backup_level=level))
                if is_timed:
                    direct.append(dict(**common, source=source, n=d["n"]))
    if counts != {"fixed": 270, "direct": 24, "archived": 12}:
        raise ValueError(
            f"Fresh baseline and/or end-to-end designs are incomplete: {counts}"
        )
    maps = {
        "fixed_policy_tuples": pd.DataFrame(fixed),
        "timed_policy_tuples": pd.DataFrame(direct),
        "typed_policy_levels": pd.DataFrame(typed).drop_duplicates(),
    }
    for name, frame in maps.items():
        frame.to_csv(
            output / f"{name}.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    physical_summaries(
        output,
        maps["fixed_policy_tuples"],
        maps["timed_policy_tuples"],
        maps["typed_policy_levels"],
    )
    (output / "design_attachment.json").write_text(
        json.dumps(counts, indent=2) + "\n", encoding="utf-8"
    )


def run(stage, output, threads=None):
    """Execute a simulation stage and write its products.

    Args:
        stage: Simulation stage name or "all" for the full simulation workflow.
        output: Directory for the simulation products.
        threads: Requested Numba workers for path generation. By default use
            up to four workers within the active Numba limit.

    Returns:
        dict or None: Verification report for "all" or "verify", otherwise None.

    Raises:
        ValueError: A requested worker count is invalid or a check fails.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if stage == "verify":
        return verify(output)
    if stage == "attach":
        return attach(output)
    if stage in ("training", "physical", "java", "all"):
        # Only path generation uses parallel kernels. Archive sampling leaves the worker pool untouched.
        configure_threads(min(4, get_num_threads()) if threads is None else threads)
        warmup()
        protocol = load_manifest("simulation_protocol.json.gz")
        if stage in ("training", "all"):
            training(output, protocol)
        if stage in ("physical", "all"):
            physical(output, protocol)
        if stage in ("java", "all"):
            from .physical.java_baseline import run as run_java

            run_java(output, generate)
    if stage in ("sampling", "all"):
        from .physical.sampling import sampling

        sampling(DATA, output, load_manifest("sample_groups.json.gz"))
    if stage == "all":
        return verify(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["training", "physical", "sampling", "java", "attach", "all", "verify"],
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/simulation")
    parser.add_argument("--threads", type=int, help="Numba path workers (default up to four).")
    args = parser.parse_args()
    run(args.stage, args.output, args.threads)
