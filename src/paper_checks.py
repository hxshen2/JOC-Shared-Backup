"""Check freshly computed results against the values in the manuscript, appendix, and supplement."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import catalog
else:
    import catalog

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REFERENCE = ROOT / "reference/paper/displayed_cells.csv"
CASES = [f"scale_{i}_ins_{j}" for i in range(3) for j in range(10)]


def read(path):
    """Read an output or input JSON record."""
    return json.loads(path.read_bytes())


def reason(error, output):
    """Describe unavailable inputs using release-relative paths where possible."""
    if isinstance(error, FileNotFoundError) and error.filename:
        filename = Path(error.filename)
        return "Missing " + (
            filename.relative_to(output).as_posix()
            if filename.is_relative_to(output)
            else filename.name
        )
    return str(error)


def instance_metrics(output):
    """Recover the experimental design and bounds from all thirty instance inputs."""
    from collections import Counter

    configurations, capacities = [], []
    grid, sizes, cutoffs = [], [], []
    economic_ranges, spot_prices, eligible, panel_ok = [], [], [], []
    balanced, heavy_valid, distinct_locations, gamma_valid, primary_counts = (
        [],
        [],
        [],
        [],
        set(),
    )
    panel_rows = []
    instances = DATA / "instances"
    distance = (
        pd.read_csv(instances / "Distance.csv").drop(columns="facility_id").to_numpy()
    )
    with np.load(DATA / "evaluation/portfolios.npz") as panels:
        for case in CASES:
            folder = instances / case
            cfg = pd.read_csv(folder / "ConfigurationSets.csv")
            configurations.append(cfg)
            plant_capacity = pd.read_csv(folder / "Capacity.csv").capacity_vm
            capacities.extend(plant_capacity)
            key = pd.read_csv(folder / "KeyParameters.csv").set_index("parameter").value
            fixed = pd.read_csv(folder / "FixedCost.csv").fixed_facility_cost
            internal = pd.read_csv(
                folder / "OperationalCost.csv"
            ).internal_vm_unit_cost.to_numpy()
            delay = pd.read_csv(
                folder / "DelayCost.csv"
            ).delay_cost_per_distance_unit.to_numpy()
            prices = pd.read_csv(folder / "SpotPrice.csv").spot_unit_price.to_numpy()
            locations = pd.read_csv(
                folder / "ServiceLocation.csv"
            ).location_id.to_numpy()
            n = len(locations)
            class_counts = cfg.drop_duplicates("service_id").vnf_count.value_counts()
            balanced.append(len(class_counts) == 3 and class_counts.nunique() == 1)
            heavy_valid.append(
                all(
                    set(group[group.is_heavy.eq(1)].catalog_index)
                    == set(group.catalog_index.nlargest(2))
                    for _, group in cfg.groupby("service_id")
                )
            )
            distinct_locations.append(len(set(locations)) == n)
            gamma_valid.append(int(key.Gamma) == int(0.4 * n))
            primary_counts.update(
                int(v) for s in cfg.vm_counts.astype(str) for v in s.split(";")
            )
            grid.append(len(fixed))
            sizes.append(n)
            cutoffs.append(int(key.N))
            economic_ranges.append(
                bool(
                    ((fixed >= 2000) & (fixed < 5000)).all()
                    and ((internal >= 20) & (internal < 50)).all()
                    and ((delay >= 0.5) & (delay < 2)).all()
                    and len(set(locations)) == n
                )
            )
            threshold = float(key.D)
            eligible.append(threshold == 5 and distance.shape == (400, 400))
            expected = []
            for location, coefficient in zip(locations, delay, strict=True):
                mask = distance[:, location] >= threshold
                expected.append(
                    round(
                        10
                        * float(
                            (
                                internal[mask] + coefficient * distance[mask, location]
                            ).max()
                        ),
                        3,
                    )
                )
            spot_prices.append(np.allclose(prices, expected, rtol=0, atol=0.00100001))
            panel = panels[case]
            heavy_counts = np.zeros(len(panel), dtype=int)
            for s in range(n):
                rows = cfg[cfg.service_id.eq(s)]
                if not np.isin(panel[:, s], rows.catalog_index).all():
                    raise ValueError(
                        f"Unknown configuration in common panel {case}/{s}"
                    )
                heavy_counts += np.isin(
                    panel[:, s], rows[rows.is_heavy.eq(1)].catalog_index
                )
            panel_ok.append(np.all(heavy_counts == int(key.Gamma)))
            panel_rows.append(len(panel))
    config = pd.concat(configurations)
    sizes_count = Counter(sizes)
    if (
        len(set(grid)) != 1
        or len(set(panel_rows)) != 1
        or len(set(sizes_count.values())) != 1
    ):
        raise ValueError("Mismatch in the instance or panel dimensions.")
    settings = catalog.physical_settings()
    meta = read(DATA / "catalog/metadata.json")
    values = dict(
        instance_count=len(CASES),
        grid_facilities=grid[0],
        instances_at_each_scale=min(sizes_count.values()),
        distinct_configs_per_service=min(
            g.groupby("service_id").catalog_index.nunique().min()
            for g in configurations
        ),
        minimum_backup_level=int(settings.backup_level.min()),
        min_plant_capacity=min(capacities),
        max_plant_capacity=max(capacities),
        economic_ranges_ok=int(all(economic_ranges)),
        spot_price_law_ok=int(all(spot_prices)),
        baseline_distance_ok=int(all(eligible)),
        min_open_facilities=min(cutoffs),
        panel_rows=panel_rows[0],
        panels_at_gamma=int(sum(panel_ok)),
        holdout_count=int(np.diff(meta["holdout"])[0]),
        blocks=len(meta["training_block_offsets"]),
        ticks_in_horizon=meta["horizon_ticks"],
        num_sizes=len(catalog.NESTED_SIZES),
        min_nested_size=min(catalog.NESTED_SIZES),
        max_nested_size=max(catalog.NESTED_SIZES),
    )
    values.update(
        vnfs_per_class_balanced=sum(balanced),
        distinct_heavy_ids=sum(heavy_valid),
        primary_vm_choices=len(primary_counts),
        unique_service_locations=sum(distinct_locations),
        service_gamma_law=sum(gamma_valid),
        baseline_horizon=float(key["T"]),
        baseline_step=float(key.delta_t),
        training_block_size=catalog.calibration().sample_count.min(),
        config_alpha=0.05 / values["distinct_configs_per_service"],
    )
    for k, group in config.groupby("vnf_count"):
        values.update(
            {
                f"vnf{k}_config_count": group.configuration_name.nunique(),
                f"vnf{k}_min_ceiling": group.max_vm_level.min(),
                f"vnf{k}_max_ceiling": group.max_vm_level.max(),
            }
        )
    return values


def coverage_metrics(output):
    """Count independently calibrated DRO backup levels strictly below the catalog ceiling."""
    all_groups = []
    for batch in range(3):
        frame = catalog.calibration(batch=batch).reset_index()
        ceiling = frame.groupby("configuration_name").backup_level.max()
        required = (
            frame[frame.compatible].groupby("configuration_name").backup_level.min()
        )
        all_groups.append(
            pd.concat([ceiling.rename("ceiling"), required.rename("selected")], axis=1)
        )
    all_rows = pd.concat(all_groups)
    return dict(
        configs=all_rows.index.nunique(),
        config_batches=len(all_rows),
        strictly_below_ceiling=int((all_rows.selected < all_rows.ceiling).sum()),
    )


def physical_metrics(output):
    """Recover physical, sharing, and stopping-rule claims from simulation output."""
    folder = output / "simulation"
    matched = pd.read_csv(folder / "sharing_by_capacity.csv").pivot(
        index=["configuration_name", "total_backup_level"],
        columns="mechanism",
        values="mean_downtime",
    )
    first = pd.read_csv(folder / "sharing_first_capacity.csv")
    target = first[first.vnfs.eq(2) & first.primaries_per_vnf.eq(1000)].iloc[0]
    saved = target.dedicated_95 - target.shared_95
    typed = pd.read_csv(folder / "typed_summary.csv")
    shifts = pd.read_csv(folder / "shifts.csv")
    stopping = pd.read_csv(folder / "stopping.csv")
    median = pd.read_csv(folder / "stopping_summary.csv")
    median025 = median[median.threshold.eq(0.025)].set_index("scale")
    median050 = median[median.threshold.eq(0.05)].set_index("scale")
    # Each setting must include zero in both the stored and regenerated comparisons.
    crossings = []
    for name in ("java_ctmc.csv", "java_ctmc_fresh.csv"):
        java = pd.read_csv(folder / name).set_index(["primary", "backup"])
        crossings.append(
            (java.difference_approx_95_lower <= 0)
            & (java.difference_approx_95_upper >= 0)
        )
    rates = pd.read_csv(folder / "rates.csv")
    # Identify the common rates shared by both one-parameter sweeps.
    failure_mode = rates.mttf.mode().item()
    repair_mode = rates.mttr.mode().item()
    failure_rows = rates[rates.mttr.eq(repair_mode)].pivot(
        index="scale", columns="mttf", values="mean_downtime"
    )
    # Two policies using the same backup capacity share one physical estimate.
    heterogeneous = pd.read_csv(folder / "heterogeneous.csv")
    values = dict(
        sharing_positive=(matched.Sharing < matched["Non-sharing"]).sum(),
        sharing_configurations=matched.reset_index().configuration_name.nunique(),
        capacity_saved=saved,
        capacity_saving_pct=100 * saved / target.dedicated_95,
        physical_estimates=len(shifts),
        simulated_paths=shifts.paths.min(),
        typed_scenarios=len(typed[["scenario", "h"]].drop_duplicates()),
        typed_size_scenarios=len(heterogeneous[["K", "scenario", "h"]].drop_duplicates()),
        typed_estimates=len(heterogeneous),
        stopping_tolerances=stopping.threshold.nunique(),
        replays_not_stopping=int(
            (
                stopping.threshold.eq(0.01) & ~stopping.stopped & stopping.n.eq(100000)
            ).sum()
        ),
        stopping_min_050=median050.n_median.min(),
        stopping_max_050=median050.n_median.max(),
        stopping_min_025=median025.n_median.min(),
        stopping_max_025=median025.n_median.max(),
        w1_decreasing_sizes=(median025.W1_mean < median050.W1_mean).sum(),
        severe_heterogeneity_min=100
        * typed.loc[
            typed.method.eq("OrderEnvelope")
            & typed.scenario.eq("opposite")
            & typed.h.eq(0.5),
            "p",
        ].min(),
        java_intervals_cross_zero=(crossings[0] & crossings[1]).sum(),
    )
    independent = pd.read_csv(folder / "holdout.csv")
    values.update(
        changes_failure_mean_declines=(failure_rows[3500] < failure_rows[2500]).sum(),
        paths_per_shift=shifts.paths.min(),
        independent_physical_family=len(independent),
        independent_paths=independent.paths.min(),
        permutations_per_series=stopping.repeat.nunique() - 1,
        baseline_failure_mean=failure_mode,
        baseline_repair_mean=repair_mode,
    )
    with np.load(DATA / "simulation/sample_statistics.npz") as samples:
        scales = ("Small", "Medium", "Large")
        values.update(
            stopping_unsafe_series=sum(
                int((samples[s + "_stopping_order"] >= catalog.SLA_TICKS).all())
                for s in scales
            ),
            stopping_reference_n=min(
                samples[s + "_stopping_reference"].sum() for s in scales
            ),
            convergence_reference_n=min(
                samples[s + "_reference"].sum() for s in scales
            ),
        )
    return values


def network_metrics(output):
    """Recompute the network sensitivity and individual allocation claims."""
    folder = output / "planning"
    costs = pd.read_csv(output / "paper/network_costs.csv").set_index("setting").total
    records = [
        read(folder / "network/network" / (name + ".json"))
        for name in ("D3", "D5", "D7", "colocation")
    ]
    base = records[1]
    budget = read(folder / "baseline_budget/budget/scale_0_ins_0/b1.00/reference.json")
    fixed = read(folder / "budget_reference/scale_0_ins_0.json")
    flows = pd.DataFrame(base["allocation"])
    vm = flows.groupby("s").value.sum()
    capacities = pd.read_csv(DATA / "instances/scale_0_ins_0/Capacity.csv")
    supplies = {
        sum(row["value"] for row in design["allocation"])
        for design in (base, fixed, budget)
    }
    return dict(
        network_increase=100 * (costs["D7"] / costs["D3"] - 1),
        colocation_increase=100 * (costs["colocation"] / costs["D5"] - 1),
        same_facilities=int(
            fixed["facilities"] == budget["facilities"] == base["facilities"]
        ),
        retained_open=sum(base["facilities"].values()),
        retained_internal=supplies.pop() if len(supplies) == 1 else np.nan,
        retained_cost=base["robust_cost"],
        budget_risk=100 * budget["summary"]["objective_risk"],
        service5_vms=vm.loc[4],
        service6_vms=vm.loc[5],
        max_capacity=capacities.capacity_vm.max(),
        service4_suppliers=flows[flows.s.eq(3)].i.nunique(),
        network_all_open5=sum(sum(d["facilities"].values()) == 5 for d in records),
        network_all_internal225=sum(
            sum(f["value"] for f in d["allocation"]) == 225 for d in records
        ),
        network_no_spot=sum(not any(d["spot"].values()) for d in records),
    )


def evaluation_metrics(output):
    """Rebuild joint risks, policy coverage and maximum design premium."""
    frame = pd.concat(
        [pd.read_csv(output / "evaluation/archive" / (case + ".csv")) for case in CASES]
    )
    sweep = frame[frame.family.eq("sweep")]
    # Mean reuses one design per instance and training block across all targets.
    design_keys = sweep[["case_id", "batch", "method", "epsilon"]].copy()
    design_keys.loc[design_keys.method.eq("Mean"), "epsilon"] = 0.05
    nested = frame[frame.family.eq("nested")]
    strict = sweep[sweep.epsilon.eq(0.01) & sweep.method.eq("OrderEnvelope")]
    groups = sweep[sweep.epsilon.eq(0.05)].groupby("method").size()
    joint = read(output / "evaluation/archive/joint_risk.json")
    policy = pd.read_csv(output / "paper/policy_comparison.csv")
    nested_table = pd.read_csv(output / "paper/nested_sample_size.csv")
    per_policy = (
        policy.assign(met=policy.minimum_sla >= 100 * (1 - policy.epsilon))
        .groupby("method")
        .met.sum()
    )
    nested_met = (
        nested_table.assign(met=nested_table.minimum_sla >= 0.95)
        .groupby("method")
        .met.sum()
    )
    return dict(
        strict_target_maximum_design_premium=100 * strict.paired_design.max(),
        distinct_design_records=len(design_keys.drop_duplicates()),
        trained_policies_at_baseline=int(groups.min()),
        baseline_designs=int(groups.min()),
        number_of_nested_cells=len(nested[["method", "n"]].drop_duplicates()),
        dro_meets_targets=per_policy.DRO,
        cvar_meets_targets=per_policy.CVaR,
        nested_dro_target_cells=nested_met.DRO,
        nested_cvar_target_cells=nested_met.CVaR,
        **{f"marginal_{i}": x for i, x in enumerate(joint["marginals"])},
    )


def budget_metrics(output):
    """Check the budget frontiers and cold-start counts reported in the paper."""
    cold = pd.read_csv(output / "paper/budget_runs.csv")
    if len(cold) != 150 or not cold.initialization.eq("cold").all():
        raise ValueError("Expected 150 cold starts.")
    root = output / "planning/baseline_budget"
    threads, numerical_budgets, rows = set(), [], []
    schedule = read(DATA / "instances/experiment_schedule.json")
    for job in schedule["budget"] + schedule["dense"]:
        record = read(root / (job["id"] + ".json"))
        summary = record["summary"]
        threads.add(summary["solver_threads"])
        budget = summary["budget"]
        numerical_budgets.append(
            abs(summary["effective_budget"] - (budget + 1e-8 * max(1, abs(budget)))) <= 1e-9
        )
        if job["initialization"] == "reference" and job["id"].startswith("budget/"):
            rows.append(dict(case_id=job["case_id"], beta=job["beta"], risk=summary["objective_risk"]))
    reference = pd.DataFrame(rows)
    by_beta = reference.pivot(
        index="case_id", columns="beta", values="risk"
    ).sort_index(axis=1)
    values = dict(
        two_iterations=cold.iterations.eq(2).sum(),
        three_iterations=cold.iterations.eq(3).sum(),
        over_180=cold.loc[cold.services.eq(30),"seconds"].gt(180).sum(),
        longest_30=cold.loc[cold.services.eq(30),"seconds"].max(),
        risk_at_baseline_min=100 * by_beta[1.0].min(),
        risk_at_baseline_max=100 * by_beta[1.0].max(),
        risk_at_120_min=100 * by_beta[1.2].min(),
        risk_at_120_max=100 * by_beta[1.2].max(),
        risk_at_080_min=100 * by_beta[0.8].min(),
        risk_at_080_max=100 * by_beta[0.8].max(),
        count_above5_at095=(by_beta[0.95] > 0.05).sum(),
        nonincreasing_curves=np.all(
            np.diff(by_beta.to_numpy(), axis=1) <= 1e-12, axis=1
        ).sum(),
    )
    first = by_beta[by_beta.index.str.endswith("_ins_0")]
    frontier = pd.read_csv(output / "paper/budget_frontier.csv").sort_values(
        ["case_id", "beta"]
    )
    timing = pd.read_csv(output / "paper/fixed_risk_times.csv").set_index("services")
    values.update(
        three_baselines_below_five=(first[1.0] < 0.05).sum(),
        three_increases_above_one=(first[1.2] > 0.01).sum(),
        maximum_budget_increment=frontier.groupby("case_id").beta.diff().max(),
        dro_15=timing.loc[15, "DRO"],
        thirty_fastest=timing.loc[30].min(),
        thirty_slowest=timing.loc[30].max(),
    )
    phases = pd.read_csv(output / "paper/direct_phases.csv")
    for n in (3000, 5000):
        measured = phases[phases.n.eq(n) & phases.method.eq("OrderEnvelope")]
        values[f"generation_{n}"] = measured.generation.mean()
    # Measure the saving relative to first use with 5,000 direct training paths.
    direct = pd.read_csv(output / "paper/direct_reliability_time.csv")
    first_use = direct[direct.method.eq("DRO")].set_index("n").first_use
    values["first_use_saving_pct"] = 100 * (1 - first_use[3000] / first_use[5000])
    matched = pd.read_csv(output / "paper/source_policy.csv")
    # Compare policies within each source and sample sources within each policy.
    attainment = matched.pivot(index="source", columns="method", values="minimum_sla")
    values["min_policy_gain"] = (attainment["DRO"] - attainment["Mean"]).min()
    values["max_source_shift"] = matched.groupby("method").minimum_sla.agg(
        lambda group: group.max() - group.min()).max()
    values["budget_threads"] = threads.pop() if len(threads) == 1 else -1
    values["budget_tolerance_law"] = int(all(numerical_budgets))
    return values


def check_all(output, allow_pending=False):
    """Write one check per registered cell or numerical statement, including timings.

    Args:
        output: The directory into which the package regenerated its experiment outputs.
        allow_pending: Write the partial ledger while long-running experiments continue.

    Returns:
        A summary with separate counts for numeric matches, observed timings, optional
        historical timing inputs, numeric differences, and still-missing evidence.
    """
    output = Path(output)
    derived = {}
    collection_errors = []
    for collect in (
        instance_metrics,
        coverage_metrics,
        physical_metrics,
        network_metrics,
        evaluation_metrics,
        budget_metrics,
    ):
        try:
            derived.update(collect(output))
        except (FileNotFoundError, KeyError, ValueError) as exc:
            collection_errors.append(
                dict(study=collect.__name__, detail=reason(exc, output))
            )

    @lru_cache
    def table(name):
        path = output / name
        return read(path) if path.suffix == ".json" else pd.read_csv(path)

    checks = []
    for spec in pd.read_csv(
        REFERENCE, keep_default_na=False, dtype={"displayed": str}
    ).to_dict("records"):
        source, key, field = spec["source"], json.loads(spec["selector"]), spec["field"]
        written, rule = spec["displayed"], spec["rule"]
        actual, status, detail = None, "MISSING", ""
        try:
            if source == "derived":
                actual = derived[field]
            else:
                data = table(source)
                if isinstance(data, dict):
                    actual = data[field]
                else:
                    match = data
                    for column, value in key.items():
                        match = match.loc[match[column].eq(value)]
                    if len(match) != 1:
                        raise ValueError(f"Matched {len(match)} rows")
                    actual = match[field].iloc[0]
            if written == "--":
                status = "MATCH" if pd.isna(actual) else "DIFFERENCE"
            else:
                actual = float(actual) * float(spec["scale"])
                expected = float(written)
                if not np.isfinite(actual):
                    status = "DIFFERENCE"
                elif rule in ("timing", "optional_timing"):
                    status = "TIMING_OBSERVED"
                else:
                    if rule == "lt":
                        ok = actual < expected
                    elif rule == "gt":
                        ok = actual > expected
                    else:
                        ok = abs(actual - expected) <= float(spec["tolerance"]) + 1e-10
                    status = "MATCH" if ok else "DIFFERENCE"
        except (FileNotFoundError, KeyError, ValueError) as exc:
            detail = reason(exc, output)
            if rule == "optional_timing" and not (output / source).exists():
                status = "OPTIONAL_ORIGINAL_ARCHIVE"
        checks.append(dict(**spec, computed=actual, status=status, detail=detail))
    ledger = pd.DataFrame(checks)
    target = output / "reports/paper_checks"
    target.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(target / "cell_ledger.csv", index=False)
    summary = dict(
        registered=len(ledger),
        statuses=ledger.status.value_counts().to_dict(),
        collection_errors=collection_errors,
    )
    (target / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if (
        ledger.status.eq("DIFFERENCE").any()
        or not allow_pending
        and ledger.status.eq("MISSING").any()
    ):
        raise ValueError(
            f"See {target / 'cell_ledger.csv'} for numerical differences or missing inputs."
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Save the ledger while experiments are still running.",
    )
    args = parser.parse_args()
    print(check_all(args.output, args.allow_pending))
