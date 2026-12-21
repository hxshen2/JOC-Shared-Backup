"""Assemble numerical tables and figures for the manuscript and supplement."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABEL = {"OrderEnvelope":"DRO", "Emp_CVaR":"CVaR", "SAA":"SAA", "Mean":"Mean"}
SERVICES = {0:6, 1:15, 2:30}
COLORS = {"DRO":"#205886", "CVaR":"#a65320", "SAA":"#398268", "Mean":"#676767"}


def read(path):
    return json.loads(path.read_bytes())


def save_figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / (name + ".pdf"), bbox_inches="tight")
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
    nested = evaluations.loc[evaluations.family.eq("nested")].groupby(["n","method"],as_index=False).agg(
        units=("case_id","size"), minimum_sla=("minimum_confidence","min"),
        mean_realized=("realized_cost","mean"), paired_realized=("paired_realized","mean"),
        robust_cost=("robust_cost","mean"))
    if len(nested)!=21 or not nested.units.eq(30).all():
        raise ValueError("Each nested sample cell requires all 30 designs.")
    nested["method"] = nested.method.map(LABEL)
    nested.to_csv(folder/"nested_sample_size.csv",index=False)
    fig, axes = plt.subplots(1,2,figsize=(8,3.1))
    for method,g in nested.groupby("method"):
        axes[0].plot(g.n,g.mean_realized/1000,".-",color=COLORS[method],label=method)
        axes[1].plot(g.n,100*g.minimum_sla,".-",color=COLORS[method],label=method)
    for ax in axes:
        ax.set(xscale="log",xlabel="Training observations")
    axes[0].set_ylabel("Mean realized total cost (thousands)")
    axes[1].set_ylabel("Minimum service attainment (%)")
    axes[1].axhline(95,ls="--",lw=.8,c="black")
    axes[0].legend(frameon=False)
    save_figure(fig,folder,"nested_sample_size")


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
    if len(frontier)!=123 or not frontier.groupby("services").size().eq(41).all():
        raise ValueError("Each dense frontier needs 41 distinct budget points.")
    fig, axes = plt.subplots(1,3,figsize=(9,3),sharey=True)
    for ax,(size,g) in zip(axes,frontier.groupby("services"),strict=True):
        if (np.diff(g.risk)>1e-12).any():
            raise ValueError(f"Nonmonotone budget frontier at {size} services.")
        ax.plot(g.beta,100*g.risk,".-",color="#205886",lw=1)
        ax.set(title=f"{size} services",xlabel="Budget ratio")
    axes[0].set_ylabel("Optimal risk (%)")
    frontier[["case_id","services","beta","risk"]].to_csv(folder/"budget_frontier.csv",index=False)
    save_figure(fig,folder,"budget_frontier")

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


def network_results(output, folder):
    settings = ("D3","D5","D7","colocation")
    original = pd.read_csv(ROOT/"data/instances/scale_0_ins_0/ServiceLocation.csv").location_id.to_numpy()
    costs, edges = [], []
    fig, axes = plt.subplots(2,2,figsize=(8.2,7))
    for setting,ax in zip(settings,axes.ravel(),strict=True):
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
        title = "Co-located, D = 5" if setting == "colocation" else f"D = {setting[1:]}"
        draw_network(ax,pd.DataFrame(edges).query("setting == @setting"),title)
    frame = pd.DataFrame(edges)
    frame.to_csv(folder/"allocation_edges.csv",index=False)
    pd.DataFrame(costs).to_csv(folder/"network_costs.csv",index=False)
    save_figure(fig,folder,"network_settings")
    fig,ax = plt.subplots(figsize=(5.2,4.5))
    draw_network(ax,frame[frame.setting.eq("D5")],"Baseline facilities and allocations")
    save_figure(fig,folder,"shared_allocation")


def draw_network(ax, flows, title):
    for r in flows.itertuples(index=False):
        ax.plot([r.facility_x,r.service_x],[r.facility_y,r.service_y],
                color="#46748e",linewidth=.5+r.quantity/11,zorder=1,alpha=.65)
    for kind,marker,color in [("facility","s","#b35b24"),("service","o","#1c4e72")]:
        nodes = flows[[kind,kind+"_x",kind+"_y"]].drop_duplicates()
        for (x,y), group in nodes.groupby([kind+"_x",kind+"_y"]):
            label = "/".join(f"{kind[0].upper()}{i+1}" for i in sorted(group[kind]))
            ax.scatter(x,y,s=30,c=color,marker=marker,zorder=2)
            ax.annotate(label,(x,y),xytext=(-3 if x >= 18 else 3,3),textcoords="offset points",
                        ha="right" if x >= 18 else "left",fontsize=7)
    ax.set(title=title,xlabel="Grid x",ylabel="Grid y",xlim=(-1,20),ylim=(-1,20),aspect="equal")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=["all",*STAGES],default="all",nargs="?")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs")
    args = parser.parse_args()
    output = args.output.resolve()
    folder = output/"paper"
    folder.mkdir(parents=True,exist_ok=True)
    for part, build in STAGES.items():
        if args.part in (part,"all"):
            build(output,folder)


if __name__ == "__main__":
    main()
