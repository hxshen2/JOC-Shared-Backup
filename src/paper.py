"""Assemble numerical tables and figures for the manuscript and supplement."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABEL = {"OrderEnvelope":"DRO", "Emp_CVaR":"CVaR", "SAA":"SAA", "Mean":"Mean"}
SERVICES = {0:6, 1:15, 2:30}
BLUE = "#245580"
GOLD = "#c07f18"
NETWORK_TITLES = {"D3": "(a) D = 3", "D5": "(b) D = 5", "D7": "(c) D = 7",
                  "colocation": "(d) D = 5, services 4 and 5 co-located"}


def read(path):
    return json.loads(path.read_bytes())


def save_figure(fig, folder, name, pad=.04):
    """Save a tightly cropped PDF with embedded TrueType fonts and close the figure.

    Args:
        fig: Matplotlib figure to export.
        folder: Existing output directory as a Path.
        name: File stem without the PDF extension.
        pad: Margin in inches, defaulting to 0.04.
    """
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(folder / (name + ".pdf"), bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def portfolio_results(output, folder):
    rows = [pd.read_csv(output/f"evaluation/archive/scale_{s}_ins_{i}.csv")
            for s in range(3) for i in range(10)]
    evaluations = pd.concat(rows, ignore_index=True)
    if len(evaluations) != 2070 or not evaluations.panels.eq(2000).all():
        raise ValueError("Incomplete full portfolio evaluation.")
    sweep = evaluations.loc[evaluations.family.eq("sweep")]
    policy = sweep.groupby(["epsilon","method"], as_index=False).agg(
        evaluations=("case_id","size"), design=("robust_cost","mean"), realized=("realized_cost","mean"),
        mean_sla=("mean_confidence","mean"), minimum_sla=("minimum_confidence","min"),
        mean_failed=("mean_failed","mean"), max_failed=("maximum_failed","max"),
        paired_design=("paired_design","mean"), paired_realized=("paired_realized","mean"))
    if len(policy)!=16 or not policy.evaluations.eq(90).all():
        raise ValueError("Each policy-target comparison requires 90 units.")
    policy["method"] = policy.method.map(LABEL)
    policy.iloc[:,5:] *= 100
    policy.to_csv(folder/"policy_comparison.csv",index=False)
    checks = {x: int(np.isclose(sweep[a],sweep[b],rtol=0,atol=1e-13).sum())
              for x,a,b in [("worst_service","minimum_confidence","domain_minimum_confidence"),
                           ("failed_share","maximum_failed","domain_maximum_failed"),
                           ("mean_risk","panel_maximum_mean","domain_maximum_mean")]}
    (folder/"full_domain_matches.json").write_text(json.dumps(checks, indent=2))
    nested = nested_results(evaluations)
    nested.to_csv(folder/"nested_sample_size.csv",index=False)
    plot_nested(nested, folder)


def nested_results(evaluations):
    """Summarize one nested training sequence across the 30 instances.

    Args:
        evaluations: DataFrame with family, n, method, case_id, panels,
            minimum_confidence, realized_cost, paired_realized, robust_cost
            and maximum_failed. Each nested row covers one design evaluated
            on 2,000 portfolios. Rates and relative costs are fractions.

    Returns:
        pd.DataFrame: One row per training size and policy, with these columns.

        - n (source dtype): Number of training observations.
        - method (str): Policy label used in the figure.
        - units (int): Number of designs aggregated across instances.
        - minimum_sla (numeric): Lowest empirical service attainment as a fraction.
        - mean_realized (float): Mean realized total cost in model cost units.
        - paired_realized (float): Mean paired cost premium over CVaR as a fraction.
        - robust_cost (float): Mean robust design cost in model cost units.
        - max_failed (numeric): Largest fraction of services below target in a portfolio.

    Raises:
        ValueError: A design is missing or duplicated, a panel count differs,
            a realized cost is nonfinite or a reliability fraction is invalid.
    """
    rows = evaluations.loc[evaluations.family.eq("nested")]
    # Check case identities so a repeated design cannot replace a missing instance.
    expected = pd.MultiIndex.from_product([
        [500, 2000, 3000, 10000, 20000, 50000, 100000],
        ["Emp_CVaR", "OrderEnvelope", "SAA"],
        [f"scale_{s}_ins_{i}" for s in SERVICES for i in range(10)]])
    if (not rows.set_index(["n", "method", "case_id"]).sort_index().index.equals(expected)
            or not rows.panels.eq(2000).all()):
        raise ValueError("Each nested sample cell requires all 30 designs and 2,000 portfolios per design.")
    if (not rows.minimum_confidence.between(0, 1).all()
            or not rows.maximum_failed.between(0, 1).all()
            or not np.isfinite(rows.realized_cost).all()):
        raise ValueError("Invalid nested sample cost or reliability measure.")
    # Give each instance equal weight for cost and retain both reliability extremes.
    nested = rows.groupby(["n","method"],as_index=False).agg(
        units=("case_id","size"), minimum_sla=("minimum_confidence","min"),
        mean_realized=("realized_cost","mean"), paired_realized=("paired_realized","mean"),
        robust_cost=("robust_cost","mean"), max_failed=("maximum_failed","max"))
    nested["method"] = nested.method.map(LABEL)
    return nested


def plot_nested(nested, folder):
    """Write Supplement Figure 4 with cost and both reliability measures.

    Args:
        nested: DataFrame with n, method, mean_realized, minimum_sla and max_failed
            from nested_results, one row per training size and policy.
        folder: Existing output directory for nested_sample_size.pdf.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for method, color, marker in [("CVaR", "#727b39", "^"), ("DRO", BLUE, "o"), ("SAA", "#a95872", "D")]:
        rows = nested[nested.method.eq(method)].sort_values("n")
        # Convert cost to thousands and both fractions to percentages only for display.
        series = (rows.mean_realized / 1000, 100 * rows.minimum_sla, 100 * rows.max_failed)
        for ax, values in zip(axes, series, strict=True):
            ax.plot(rows.n, values, marker=marker, color=color, label=method)
    axes[1].axhline(95, ls="--", lw=1, color="#555555")
    labels = ("Mean realized total cost (thousands)", "Minimum service SLA (%)",
              "Maximum failed-service fraction (%)")
    for ax, label in zip(axes, labels, strict=True):
        ax.set_xscale("log")
        ax.set_xlabel("Nested training sample size", fontsize=9)
        ax.set_ylabel(label, fontsize=9)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8)
    save_figure(fig, folder, "nested_sample_size")


def budget_results(output, folder):
    schedule = read(ROOT/"data/instances/experiment_schedule.json")
    rows = []
    for group in ("budget", "dense"):
        for job in schedule[group]:
            if group == "dense" and job["initialization"] != "reference":
                continue
            d = read(output/"planning/baseline_budget"/(job["id"]+".json"))
            summary = d["summary"]
            if d["job"] != job or summary["status"] != "OPTIMAL_CERTIFIED":
                raise ValueError(f"Budget registration or certificate differs: {job['id']}")
            rows.append(dict(group=group,case_id=job["case_id"],beta=job["beta"],
                initialization=job["initialization"],services=SERVICES[int(job["case_id"].split("_")[1])],
                risk=summary["objective_risk"],fixed_risk=d["fixed_facility_risk"],seconds=d["solve_seconds"],
                iterations=summary["outer_iterations"],restricted=summary["master_threshold_checks"],
                full=summary["threshold_checks"]))

    base = pd.DataFrame(rows)
    primary = base[base.group.eq("budget")]
    cold = primary[primary.initialization.eq("cold")].copy()
    expected = pd.MultiIndex.from_product(
        [[f"scale_{i}_ins_{j}" for i in range(3) for j in range(10)], [.9,.95,1.,1.05,1.1]])
    if not cold.set_index(["case_id","beta"]).sort_index().index.equals(expected):
        raise ValueError("Expected one cold start at each of five budgets for every instance.")
    if not np.isfinite(cold.seconds).all() or (cold.seconds <= 0).any():
        raise ValueError("Invalid cold-start time.")
    cold.to_csv(folder/"budget_runs.csv",index=False)
    effort = cold.groupby("services").agg(
        cases=("case_id","size"),mean_seconds=("seconds","mean"),median_seconds=("seconds","median"),
        iterations=("iterations","mean"),restricted=("restricted","mean"),full=("full","mean"))
    effort.to_csv(folder/"search_effort.csv")
    by_rounds = cold.groupby(["services","iterations"]).agg(
        cases=("case_id","size"),median_seconds=("seconds","median"),maximum_seconds=("seconds","max"),
        over_180=("seconds",lambda values: (values > 180).sum()))
    by_rounds.to_csv(folder/"budget_iterations.csv")
    # Baseline facility evaluations supply the fixed-layout counterfactual and the dense frontier.

    ref = primary[primary.initialization.eq("reference")].copy()
    agg = ref.groupby(["beta","services"]).risk.mean().unstack()*100
    agg["all"] = ref.groupby("beta").risk.mean()*100
    agg.to_csv(folder/"seven_budgets.csv")
    central = ref[ref.beta.between(.9,1.1)].copy()
    if len(central)!=150 or central.fixed_risk.isna().any():
        raise ValueError("Missing fixed-facility comparison.")
    central["decrease"] = central.fixed_risk-central.risk
    central["improved"] = central.decrease>1e-12
    comparison = central.groupby("beta").agg(fixed=("fixed_risk","mean"),optimized=("risk","mean"),
        decrease=("decrease","mean"),improved=("improved","sum"))
    comparison[["fixed","optimized","decrease"]] *= 100
    comparison.to_csv(folder/"facility_choice.csv")
    if len(ref) != 210 or ref.duplicated(["case_id","beta"]).any():
        raise ValueError("Expected seven distinct budget ratios per instance.")

    frontier = base[base.initialization.eq("reference") & base.case_id.str.endswith("_ins_0") &
                    base.group.isin(["dense","budget"])].sort_values(["services","beta"])
    plot_frontier(frontier, folder)
    frontier[["case_id","services","beta","risk"]].to_csv(folder/"budget_frontier.csv",index=False)

    timing = []
    for job in schedule["fixed_timing"]:
        d = read(output/"planning/timing"/(job["id"]+".json"))
        timing.append(dict(case_id=job["case_id"],method=LABEL[job["method"]],seconds=d["solve_seconds"]))
    timed = pd.DataFrame(timing)
    if len(timed)!=360 or not timed.groupby(["case_id","method"]).size().eq(3).all():
        raise ValueError("Expected three fresh launches per fixed-design timing.")
    medians = timed.groupby(["case_id","method"],as_index=False).seconds.median()
    medians["services"] = medians.case_id.str.split("_").str[1].astype(int).map(SERVICES)
    medians.groupby(["services","method"]).seconds.mean().unstack().to_csv(folder/"fixed_risk_times.csv")


def plot_frontier(frontier, folder):
    """Write manuscript Figure 4 with three magnified views below 5% risk.

    Args:
        frontier: DataFrame with case_id, beta (budget multiplier) and risk
            (fraction) for instance zero at each scale.
        folder: Existing output directory for budget_frontier.pdf.

    Raises:
        ValueError: The budget grid is incomplete, a risk is invalid or risk
            increases with budget beyond the numerical tolerance.
    """
    if len(frontier) != 123 or not frontier.risk.between(0, 1).all():
        raise ValueError("Expected 123 budget points with valid risks.")
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.15), sharey=True)
    fig.subplots_adjust(left=.12, right=.885, bottom=.17, top=.84)
    styles = [("a", "#2369a0", "o"), ("b", "#c45e25", "s"), ("c", "#6b7737", "^")]
    for scale, ax, (letter, color, marker) in zip(SERVICES, axes, styles, strict=True):
        # Order by budget before checking monotonicity and connecting sampled points.
        g = frontier[frontier.case_id.eq(f"scale_{scale}_ins_0")].sort_values("beta")
        if len(g) != 41 or not np.allclose(g.beta, np.arange(80, 121) / 100, rtol=0, atol=1e-12):
            raise ValueError("Each dense frontier needs all 41 budget points.")
        if (np.diff(g.risk) > 1e-12).any():
            raise ValueError(f"Nonmonotone budget frontier at {SERVICES[scale]} services.")
        ax.plot(g.beta, 100*g.risk, marker=marker, color=color, ms=2.4, lw=.9)
        ax.set(xlim=(.79, 1.21), ylim=(0, 103), xticks=[.8, .9, 1., 1.1, 1.2])
        ax.set_title(f"({letter}) {SERVICES[scale]} services", fontsize=8.5, pad=5)
        ax.set_xlabel(r"Budget multiplier $\beta$", fontsize=8, labelpad=3)
        ax.tick_params(labelsize=7, length=2.5, pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.axhline(5, color="#555555", ls="--", lw=.7)
        ax.text(.8, 9, "5% risk\ntarget", color="#555555", fontsize=7, linespacing=1.05, va="bottom")
        ax.add_patch(Rectangle((1, 0), .2, 5, fill=False, ec="#888888", lw=.6, zorder=1.9))
        # Center the inset over the highlighted budget interval in axes coordinates.
        center = (1.1 - ax.get_xlim()[0]) / np.ptp(ax.get_xlim())
        inset = ax.inset_axes([center - .26, .53, .52, .34])
        ax.annotate("", xy=(.5, 0), xycoords=inset.transAxes,
                    xytext=(1.1, 5), textcoords="data", zorder=1.9,
                    arrowprops=dict(arrowstyle="->", color="#888888", lw=.65, shrinkA=0, shrinkB=13,
                                    mutation_scale=8))
        low = g[g.beta.ge(1)]
        inset.plot(low.beta, 100*low.risk, marker=marker, color=color, ms=2.1, lw=.85)
        inset.set(xlim=(1, 1.2), ylim=(0, 5), xticks=[1, 1.1, 1.2], yticks=range(1, 6))
        inset.set_title("Low-risk detail", fontsize=6.8, pad=3)
        inset.tick_params(labelsize=6.8, length=2, pad=1.5)
        inset.grid(alpha=.15)
        inset.spines[:].set(color="#888888", linewidth=.55)
    axes[0].set_ylabel("Optimal qualification risk (%)", fontsize=8, labelpad=3)
    save_figure(fig, folder, "budget_frontier")


def network_results(output, folder):
    original = pd.read_csv(ROOT/"data/instances/scale_0_ins_0/ServiceLocation.csv").location_id.to_numpy()
    costs, edges = [], []
    for setting in NETWORK_TITLES:
        d = read(output/"planning/network/network"/(setting+".json"))
        s = d["summary"]
        costs.append(dict(setting=setting,facility=s["fixed_facility_cost"],internal=s["internal_provisioning_cost"],
            distance=s["distance_delay_weighted_cost"],spot=s["spot_procurement_cost"],total=d["robust_cost"]))
        loc = original.copy()
        if setting=="colocation":
            loc[4] = loc[3]
        for flow in d["allocation"]:
            i,j,amount = flow["i"],flow["s"],flow["value"]
            edges.append(dict(setting=setting,facility=i,service=j,configuration=d["worst_scenario"][str(j)],
                quantity=amount,facility_x=i%20,facility_y=i//20,service_x=loc[j]%20,service_y=loc[j]//20))
    frame = pd.DataFrame(edges)
    frame.to_csv(folder/"allocation_edges.csv",index=False)
    pd.DataFrame(costs).to_csv(folder/"network_costs.csv",index=False)
    plot_networks(frame, folder)


def plot_networks(frame, folder):
    """Write Supplement Figures 2 and 3 from the same four retained allocations.

    Args:
        frame: DataFrame with setting, facility, service, quantity (VMs),
            facility_x, facility_y, service_x and service_y for each positive flow.
        folder: Output directory for shared_allocation.pdf and network_settings.pdf.

    Raises:
        ValueError: Settings, connections, service coverage, facility counts
            or total VM allocations are inconsistent with the reported designs.
    """
    if (set(frame.setting) != set(NETWORK_TITLES)
            or frame.duplicated(["setting", "facility", "service"]).any()
            or not frame.quantity.gt(0).all()):
        raise ValueError("Invalid allocation settings or edges.")
    for setting, flows in frame.groupby("setting"):
        if (flows.facility.nunique() != 5 or set(flows.service) != set(range(6))
                or flows.quantity.sum() != 225):
            raise ValueError(f"Incomplete network allocation for {setting}.")
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.4), layout="constrained")
    for ax, (setting, title) in zip(axes.flat, NETWORK_TITLES.items(), strict=True):
        draw_network(ax, frame[frame.setting.eq(setting)], title)
    network_legend(fig)
    save_figure(fig, folder, "network_settings", pad=.08)
    # The shared allocation is the baseline D5 panel with facility labels added.
    fig, ax = plt.subplots(figsize=(5, 5.2), layout="constrained")
    draw_network(ax, frame[frame.setting.eq("D5")], "Shared recovered allocation", label_facilities=True)
    network_legend(fig)
    save_figure(fig, folder, "shared_allocation", pad=.08)


def network_legend(fig):
    """Add a common legend for facilities and service locations.

    Args:
        fig: Matplotlib figure containing one or more allocation panels.
    """
    handles = [Line2D([], [], marker=marker, color=color, markersize=size, ls="", label=label)
               for marker, color, size, label in [("s", BLUE, 6, "Open facility"),
                                                 ("*", GOLD, 10, "Service location")]]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)


def draw_network(ax, flows, title, label_facilities=False):
    """Draw one retained allocation on the 20 by 20 location grid.

    Args:
        ax: Matplotlib axes for the allocation.
        flows: DataFrame for one setting with facility, service, quantity (VMs),
            facility_x, facility_y, service_x and service_y. IDs start at zero.
        title: Panel title.
        label_facilities: Show facility IDs in addition to the service labels.
    """
    x, y = np.meshgrid(range(20), range(20))
    ax.scatter(x, y, s=5, color="#d1d1d1", zorder=1)
    for r in flows.itertuples(index=False):
        ax.plot([r.facility_x,r.service_x],[r.facility_y,r.service_y],
                color=BLUE, linewidth=.5+r.quantity/40, zorder=1, alpha=.58)
    for facility, x, y in flows[["facility", "facility_x", "facility_y"]].drop_duplicates().itertuples(index=False):
        ax.scatter(x, y, s=49, marker="s", color=BLUE, edgecolors="white", linewidth=.5, zorder=3)
        if label_facilities:
            ax.annotate(f"F{facility+1}", (x, y), xytext=(4, -12), textcoords="offset points",
                        color=BLUE, fontsize=9)
    # Group co-located services under one marker and display one-based IDs.
    for (x, y), group in flows.groupby(["service_x", "service_y"]):
        label = "S" + ",".join(str(i+1) for i in sorted(group.service.unique()))
        ax.scatter(x, y, s=120, marker="*", color=GOLD, edgecolors="white", linewidth=.3, zorder=4)
        ax.annotate(label, (x, y), xytext=(4, 5), textcoords="offset points", fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set(xlabel="Grid coordinate", ylabel="Grid coordinate", xlim=(-1, 21), ylim=(-1, 21),
           aspect="equal", xticks=range(0, 21, 5), yticks=range(0, 21, 5))
    ax.spines[["top", "right"]].set_visible(False)


def source_policy(output, folder, direct, physics):
    """Match both training sources on the same cases, panels and CTMC holdout."""
    cases = [f"scale_{i}_ins_0" for i in range(3)]
    archive = pd.concat([pd.read_csv(output/f"evaluation/archive/{case}.csv") for case in cases])
    policies = ["Mean", "OrderEnvelope"]
    results = []
    for source, family, frame in [("archived_Java","sweep",archive), ("direct_CTMC","direct",direct)]:
        sample = frame.loc[frame.family.eq(family) & frame.n.eq(3000) & frame.batch.eq(0)
                           & frame.epsilon.eq(.05) & frame.method.isin(policies)]
        test = physics.loc[physics.source.eq(source) & physics.n.eq(3000)]
        for method in policies:
            rows = sample[sample.method.eq(method)]
            if sorted(rows.case_id) != cases or not rows.panels.eq(2000).all():
                raise ValueError(f"Unmatched portfolios for {source}/{method}")
            risk = test.loc[test.method.eq(method), "p"].item()
            if not 0 <= risk <= 1 or not np.isfinite(rows.realized_cost).all():
                raise ValueError(f"Invalid estimate for {source}/{method}")
            results.append(dict(source=source,method=LABEL[method],n=3000,instances=len(rows),
                                portfolios=rows.panels.sum(),mean_realized=rows.realized_cost.mean(),
                                minimum_sla=100*(1-risk)))
    table = pd.DataFrame(results).sort_values("method", ascending=False, kind="stable")
    table.to_csv(folder/"source_policy.csv",index=False)


def direct_results(output, folder):
    case_rows = pd.concat([pd.read_csv(output/f"evaluation/direct/scale_{i}_ins_0.csv")
                           for i in range(3)],ignore_index=True)
    sim = output/"simulation"
    times = pd.read_csv(sim/"training/times.csv")
    physics = pd.read_csv(sim/"timed_reliability.csv")
    physical = pd.read_csv(ROOT/"data/catalog/physical_settings.csv")
    new = []
    for row in case_rows.itertuples(index=False):
        case = row.case_id
        name = f"{row.method}_n{row.n}_b0_eps005_{case}.json"
        d = read(output/"planning/direct"/name)
        cfg = pd.read_csv(ROOT/f"data/instances/{case}/ConfigurationSets.csv")
        populations = physical.loc[physical.configuration_name.isin(cfg.configuration_name),"primary"].unique()
        records = times[times.n.eq(row.n) & times.primary.isin(populations)]
        if len(records)!=len(populations):
            raise ValueError("Missing simulation time for an instance's physical setting.")
        generation = records.generation_seconds.sum()+records.store_seconds.sum()
        planning = d["phase_seconds"]["planning"]
        new.append(dict(case_id=case,n=row.n,method=row.method,paired_realized=row.paired_realized,
            generation=generation,planning=planning,evaluation=row.evaluation_seconds,
            first_use=generation+planning+row.evaluation_seconds))
    phases = pd.DataFrame(new)
    phases.to_csv(folder/"direct_phases.csv",index=False)
    timings = phases.groupby(["n","method"],as_index=False)[["paired_realized","planning","first_use"]].mean()
    independent = physics[physics.source.eq("direct_CTMC")]
    if len(timings)!=8 or len(independent)!=8:
        raise ValueError("Missing direct-CTMC policy or independent estimate.")
    result = timings.merge(independent,on=["n","method"],validate="one_to_one")
    result["method"] = result.method.map(LABEL)
    result["minimum_sla"] = 100*(1-result.p)
    result[["paired_realized","lower","upper"]] *= 100
    result.to_csv(folder/"direct_reliability_time.csv",index=False)
    source_policy(output, folder, case_rows, physics)


def sharing_results(output, folder):
    source = pd.read_csv(output/"simulation/sharing_by_capacity.csv")
    group = source[source.configuration_name.eq("m2n[1000 1000]") & source.total_backup_level.isin([16,20,22,24,26,28])]
    wide = group.pivot(index="total_backup_level",columns="mechanism",values=["mean_downtime","safe_500"])
    result = pd.DataFrame(dict(shared=wide["mean_downtime"]["Sharing"],dedicated=wide["mean_downtime"]["Non-sharing"],
                                shared_conf=100*wide["safe_500"]["Sharing"],dedicated_conf=100*wide["safe_500"]["Non-sharing"]))
    result["reduction"] = 100*(1-result.shared/result.dedicated)
    result["gain"] = result.shared_conf-result.dedicated_conf
    result.to_csv(folder/"shared_dedicated.csv")


STAGES = {"panels":portfolio_results, "budget":budget_results, "network":network_results,
          "direct":direct_results, "sharing":sharing_results}


def archived_figures(folder):
    """Regenerate four plots and the nested sample table from archived records.

    Args:
        folder: Existing output directory for the PDFs and nested_sample_size.csv.

    Raises:
        AssertionError: The portfolio summaries differ from the archived table.
        ValueError: An allocation, budget grid or nested evaluation fails validation.
    """
    reference = ROOT / "reference"
    figures = reference / "figures"
    # The archived summary omits max_failed, so recover it from the individual designs.
    nested = nested_results(pd.read_csv(reference / "portfolio_checks.csv.gz"))
    archived = pd.read_csv(figures / "nested_sample_size.csv")
    keys = ["n", "method"]
    pd.testing.assert_frame_equal(nested[archived.columns].set_index(keys).sort_index(),
                                  archived.set_index(keys).sort_index(), rtol=1e-12, atol=1e-12)
    nested.to_csv(folder / "nested_sample_size.csv", index=False)
    plot_nested(nested, folder)
    plot_frontier(pd.read_csv(figures / "budget_frontier.csv"), folder)
    plot_networks(pd.read_csv(figures / "allocation_edges.csv"), folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=["all","figures",*STAGES],default="all",nargs="?",
                        help="Use figures to plot only the archived comparisons.")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs")
    args = parser.parse_args()
    output = args.output.resolve()
    folder = output/"paper"
    folder.mkdir(parents=True,exist_ok=True)
    if args.part == "figures":
        archived_figures(folder)
        return
    for part, build in STAGES.items():
        if args.part in (part,"all"):
            build(output,folder)


if __name__ == "__main__":
    main()
