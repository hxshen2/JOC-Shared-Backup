"""Evaluate freshly solved designs on the published common portfolio panels."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .planning import load_case
from .planning_model.backend import cplex, configure_parameters

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("OrderEnvelope", "Emp_CVaR", "SAA", "Mean")
EPSILONS = (.01, .03, .05, .10)
SIZES = (500, 2000, 3000, 10000, 20000, 50000, 100000)
HOLDOUT = 100000


def design_path(output, case_id, method, n, batch, epsilon, direct=False):
    folder = "direct" if direct else "designs"
    # Mean uses the same trained decision at all four risk targets.
    price_target = .05 if method == "Mean" else epsilon
    name = f"{method}_n{n}_b{batch}_eps{round(100 * price_target):03d}_{case_id}.json"
    return output / "planning" / folder / name


class PanelRecourse:
    """Reuse an integer network across portfolios with the same open facilities."""

    def __init__(self, instance, facilities):
        self.model = cplex.Cplex()
        model = self.model
        configure_parameters(model, threads=4)
        for setter in (model.set_log_stream, model.set_results_stream,
                       model.set_error_stream, model.set_warning_stream):
            setter(None)
        n = int(instance["service_count"])
        self.opened = [i for i, decision in enumerate(facilities) if decision]
        self.fixed = sum(instance["fixed_cost"][i] for i in self.opened)
        arcs = [(i, s) for s in range(n) for i in instance["eligible_facilities"][s]
                if facilities[i]]
        self.n = n
        self.cache = {}
        self.prices = np.array([instance["internal_unit_cost"][i, s] for i, s in arcs] +
                               [instance["spot_price"][s] for s in range(n)])
        model.variables.add(obj=self.prices.tolist(), types="I" * len(self.prices))
        outgoing = {i: [] for i in self.opened}
        incoming = [[len(arcs) + s] for s in range(n)]
        for j, (i, s) in enumerate(arcs):
            outgoing[i].append(j)
            incoming[s].append(j)
        rows = list(outgoing.values()) + incoming
        model.linear_constraints.add(
            lin_expr=[cplex.SparsePair(ind=cols, val=[1.] * len(cols)) for cols in rows],
            senses="L" * len(self.opened) + "G" * n,
            rhs=[float(instance["capacity"][i]) for i in self.opened] + [0.] * n,
        )
        self.demand_rows = list(range(len(self.opened), len(rows)))

    def calculate(self, demand):
        key = tuple(map(int, demand))
        if key not in self.cache:
            model = self.model
            model.linear_constraints.set_rhs(list(zip(self.demand_rows, key)))
            model.solve()
            solution = model.solution
            if solution.get_status() != solution.status.MIP_optimal:
                raise RuntimeError(f"Recourse status: {solution.get_status_string()}")
            values = np.array(solution.get_values())
            integer = np.rint(values)
            objective = float(self.prices @ integer)
            if (np.max(np.abs(integer - values)) > 1e-7
                    or abs(objective - solution.MIP.get_best_objective()) > 1e-6
                    or np.min(solution.get_linear_slacks()[:len(self.opened)], initial=0) < -1e-7
                    or np.max(np.abs(solution.get_linear_slacks()[len(self.opened):]), initial=0) > 1e-7):
                raise ArithmeticError("The recovered network flow failed its cost or feasibility check.")
            self.cache[key] = float(self.fixed + objective)
        return self.cache[key]


def maximum_over_domain(options, gamma):
    """Maximize a separable sum over a portfolio with at most gamma heavy choices."""
    best = np.full(gamma + 1, -np.inf)
    best[0] = 0
    for light, heavy in options:
        after = best + light
        after[1:] = np.maximum(after[1:], best[:-1] + heavy)
        best = after
    return float(best.max())


def domain_extrema(instance, settings, target):
    """Return worst maximum, failure fraction and average using exact integer counts."""
    n = int(instance["service_count"])
    gamma = int(instance["gamma"])
    light_heavy = []
    for s in range(n):
        groups = [[], []]
        for c in instance["configuration_sets"][s]:
            groups[int(c in instance["heavy_configurations"][s])].append(settings[s, c])
        light_heavy.append(groups)
    forced = sum(not light for light, _ in light_heavy)
    if forced > gamma:
        raise ValueError("Empty configuration domain.")
    maximum = max(max(group) for light, heavy in light_heavy
                  for h, group in enumerate((light, heavy))
                  if group and forced - int(not light) + h <= gamma)
    failure_options = [[max((int(x > target) for x in g), default=-np.inf) for g in groups]
                       for groups in light_heavy]
    count_options = [[max(g, default=-np.inf) for g in groups] for groups in light_heavy]
    return (maximum, round(maximum_over_domain(failure_options, gamma)),
            round(maximum_over_domain(count_options, gamma)))


def evaluate_design(design, panel, counts, networks, instance):
    """Compute costs and empirical marginal violations for the same ordered portfolios."""
    n = int(instance["service_count"])
    pairs = {(int(p["s"]), int(p["c"])): p for p in design["pair_rules"]}
    if panel.shape[1] != n or set(pairs) != {
        (s, c) for s in range(n) for c in instance["configuration_sets"][s]
    }:
        raise ValueError("A trained service/configuration rule or panel column is missing.")
    shape = (n, max(c for _, c in pairs) + 1)
    demands = np.full(shape, -1, dtype=np.int64)
    violations = np.full(shape, -1, dtype=np.int64)
    for (s, c), row in pairs.items():
        demands[s, c] = int(row["demand"])
        violations[s, c] = int(counts[int(row["catalog_row"])])
    if (demands[np.arange(n), panel] < 0).any():
        raise ValueError("Panel includes a configuration outside the case domain.")
    facilities = tuple(int(design["facilities"][str(i)]) for i in range(int(instance["facility_count"])))
    if facilities not in networks:
        networks[facilities] = PanelRecourse(instance, facilities)
    network = networks[facilities]
    if abs(network.fixed - float(design["fixed_cost"])) > 1e-6:
        raise ValueError("Design and recourse facility costs differ.")
    unique, inverse = np.unique(demands[np.arange(n), panel], axis=0, return_inverse=True)
    realized = np.array([network.calculate(d) for d in unique])[inverse.reshape(-1)]
    if np.max(realized) > float(design["robust_cost"]) + 1e-6:
        raise ValueError("A portfolio cost exceeds the certified design cost.")
    return realized, violations[np.arange(n), panel], {k: int(violations[k]) for k in pairs}


def families(smoke):
    if smoke:
        return [("sweep", .05, 3000, 0, POLICIES)]
    sweep = [("sweep", e, 3000, b, POLICIES) for e in EPSILONS for b in range(3)]
    nested = [("nested", .05, n, 0, POLICIES[:3]) for n in SIZES]
    return sweep + nested


def run_case(output, case, smoke=False, direct=False):
    with np.load(ROOT / "data/evaluation/portfolios.npz", allow_pickle=False) as panels:
        panel = panels[case]
    if smoke:
        panel = panel[:100]
    counts = np.load(ROOT / "data/catalog/holdout_counts.npy", allow_pickle=False)
    instance = load_case(case)
    heavy = sum(np.isin(panel[:,s],list(instance["heavy_configurations"][s]))
                for s in range(int(instance["service_count"])))
    if not np.all(heavy == instance["gamma"]):
        raise ValueError("The common panel must attain the paper's configuration budget on every row.")
    networks = {}
    schedule = families(smoke)
    if direct:
        schedule = [("direct", .05, n, 0, POLICIES) for n in (3000, 5000)]
    folder = output / ("evaluation_smoke" if smoke else "evaluation") / ("direct" if direct else "archive")
    folder.mkdir(exist_ok=True, parents=True)
    costs_by_design = {}
    statistics = []
    try:
        for family, epsilon, n, batch, methods in schedule:
            evaluated = {}
            for method in methods:
                path = design_path(output, case, method, n, batch, epsilon, direct)
                design = json.loads(path.read_bytes())
                if path.name not in costs_by_design:
                    if direct:
                        # First-use timing starts each policy with an empty recourse cache.
                        for engine in networks.values():
                            engine.model.end()
                        networks.clear()
                    started = perf_counter()
                    costs, risks, settings = evaluate_design(design, panel, counts, networks, instance)
                    costs_by_design[path.name] = dict(costs=costs, risks=risks, settings=settings,
                        robust=float(design["robust_cost"]), evaluation_seconds=perf_counter()-started,
                        cost_digest=hashlib.sha256(np.rint(costs*1e6).astype("<i8").tobytes()).hexdigest(),
                        count_digest=hashlib.sha256(risks.astype("<i4").tobytes()).hexdigest())
                evaluated[method] = costs_by_design[path.name]
                if (family, case, epsilon, batch, method) == ("sweep", "scale_0_ins_0", .05, 0, "OrderEnvelope"):
                    retained = sorted((int(s), int(c)) for s, c in design["worst_scenario"].items())
                    probs = [evaluated[method]["settings"][p] / HOLDOUT for p in retained]
                    (folder / "joint_risk.json").write_text(json.dumps(dict(
                        marginals=probs, independent=1-float(np.prod(1-np.array(probs))),
                        nested=max(probs), union_bound=min(1.0, sum(probs))), indent=2))
            reference = evaluated["Emp_CVaR"]
            for method, record in evaluated.items():
                cost, risks = record["costs"], record["risks"]
                threshold = round(HOLDOUT * epsilon)
                maximum, failed, total = domain_extrema(instance, record["settings"], threshold)
                nservices = panel.shape[1]
                statistics.append(dict(family=family, case_id=case, epsilon=epsilon, n=n,
                    batch=batch, method=method, panels=len(cost), robust_cost=record["robust"],
                    realized_cost=cost.mean(), paired_design=record["robust"]/reference["robust"]-1,
                    paired_realized=np.mean(cost/reference["costs"]-1), mean_confidence=1-risks.mean()/HOLDOUT,
                    minimum_confidence=1-risks.max()/HOLDOUT, mean_failed=(risks > threshold).mean(),
                    maximum_failed=(risks > threshold).sum(axis=1).max()/nservices,
                    domain_minimum_confidence=1-maximum/HOLDOUT, domain_maximum_failed=failed/nservices,
                    panel_maximum_mean=risks.sum(axis=1).max()/(nservices*HOLDOUT),
                    domain_maximum_mean=total/(nservices*HOLDOUT), evaluation_seconds=record["evaluation_seconds"],
                    cost_digest=record["cost_digest"], count_digest=record["count_digest"]))
    finally:
        for engine in networks.values():
            engine.model.end()
    target = folder / f"{case}.csv"
    scratch = target.with_suffix(".tmp")
    pd.DataFrame(statistics).to_csv(scratch, index=False)
    scratch.replace(target)
    np.savez_compressed(folder / f"{case}.npz", **{
        Path(k).stem: value["costs"] for k, value in costs_by_design.items()})
    print(f"{case}: {len(statistics)} policy evaluations on {len(panel)} portfolios each", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs")
    parser.add_argument("--case", help="Process a single case, e.g. scale_0_ins_0.")
    parser.add_argument("--smoke", action="store_true", help="Evaluate 100 portfolios on the first six-service case.")
    parser.add_argument("--direct", action="store_true", help="Evaluate first-use direct-CTMC designs for R2.9.")
    args = parser.parse_args()
    cases = [f"scale_{s}_ins_{i}" for s in range(3) for i in range(1 if args.direct else 10)]
    if args.case:
        if args.case not in cases:
            parser.error("Unknown case for this study.")
        cases = [args.case]
    elif args.smoke:
        cases = cases[:1]
    for case in cases:
        run_case(args.output.resolve(), case, args.smoke, args.direct)


if __name__ == "__main__":
    main()

