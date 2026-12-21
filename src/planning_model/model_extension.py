"""Solve the budget-constrained Extension model on its finite risk frontier."""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

from .backend import LinearModel

from . import settings
from .model_original import solve_worst_cost
from .solver_core import (
    add_facilities,
    add_network,
    default_scenario,
    project_demands,
    solve_model,
    solve_network_recourse,
)


def test_fixed_threshold(
    instance: dict[str, object],
    risk_data: dict[str, object],
    facility_decision: dict[int, int],
    budget: float,
    threshold_index: int,
    log_directory: Path,
    label: str,
) -> dict[str, object]:
    """Test one risk breakpoint for a fixed facility design.

    The breakpoint is projected to pair-level demands. A reachable pair with no
    compatible level gives an analytical infeasibility witness; otherwise the
    grouped worst-cost oracle evaluates the complete uncertainty set. Its
    incumbent and maximization bound classify the fixed design as feasible,
    infeasible, or unresolved against the hard budget.

    Args:
        instance: Plain frozen instance dictionary.
        risk_data: Plain finite risk-table dictionary.
        facility_decision: Fixed binary facility decision.
        budget: Raw hard budget in cost units.
        threshold_index: Position in the sorted finite breakpoint array.
        log_directory: Directory receiving CPLEX text logs.
        label: Unique reference or outer-iteration log prefix.

    Returns:
        dict[str, object]: Feasibility classification, actual adversarial
        scenario, cost witness, projected demand/level maps, and optional solver
        statistics.

    Raises:
        ValueError: If a projected risk domain or reachable configuration is invalid.
        RuntimeError: If the complete grouped oracle does not solve to optimality.
    """
    # --- Finite Threshold Projection ---
    threshold = float(risk_data["breakpoints"][threshold_index])

    # Projection either supplies one demand per pair or exposes analytically incompatible pairs.
    projection = project_demands(instance, risk_data, threshold)
    service_count = int(instance["service_count"])
    # Fixed facility cost is known before the recourse oracle because x is fixed in this test.
    fixed_cost = sum(
        float(instance["fixed_cost"][facility]) * int(facility_decision[facility])
        for facility in range(int(instance["facility_count"]))
    )
    # Add only a documented floating-point comparison tolerance; the raw paper budget remains unchanged.
    effective_budget = float(budget) + settings.MONETARY_RELATIVE_TOLERANCE * max(1.0, abs(float(budget)))

    # --- Reachable Incompatible-Pair Certificate ---
    for invalid_service, invalid_configuration in projection["invalid_pairs"]:
        # Embed the incompatible pair into a deterministic legal scenario before declaring robust infeasibility.
        scenario = default_scenario(instance)
        scenario[int(invalid_service)] = int(invalid_configuration)
        # Replacing one configuration is a valid witness only when the resulting global heavy count respects Gamma.
        heavy_count = sum(
            int(scenario[service] in instance["heavy_configurations"][service])
            for service in range(service_count)
        )
        if heavy_count <= int(instance["gamma"]):
            # No optimization is required because this reachable scenario has no compatible level at the threshold.
            return {
                "classification": "INFEASIBLE",
                "threshold_index": threshold_index,
                "threshold": threshold,
                "scenario": scenario,
                "total_cost": None,
                "fixed_cost": fixed_cost,
                "projection": projection,
                "statistic": None,
            }

    # --- Exact Grouped Worst-Cost Test ---
    # All reachable pairs are compatible, so the exact fixed-x grouped oracle can evaluate robust budget feasibility.
    oracle = solve_worst_cost(
        instance,
        facility_decision,
        projection["demands"],
        f"{label}_threshold_{threshold_index:04d}",
        log_directory,
    )
    # The maximization incumbent and bound support opposite one-sided classifications even with zero MIP gaps.
    total_cost = fixed_cost + float(oracle["worst_recourse_cost"])
    total_cost_bound = fixed_cost + float(oracle["worst_recourse_bound"])
    # A MAX upper bound below budget proves feasibility; an incumbent above budget proves infeasibility.
    if total_cost_bound <= effective_budget:
        classification = "FEASIBLE"
    elif total_cost > effective_budget:
        classification = "INFEASIBLE"
    else:
        # A remaining incumbent/bound interval crossing the budget cannot support an exact classification.
        classification = "UNRESOLVED"

    # Retain the actual oracle scenario even when classification uses a bound, because scenario cuts need witnesses.
    return {
        "classification": classification,
        "threshold_index": threshold_index,
        "threshold": threshold,
        "scenario": oracle["scenario"],
        "total_cost": total_cost,
        "total_cost_bound": total_cost_bound,
        "fixed_cost": fixed_cost,
        "projection": projection,
        "statistic": oracle["statistic"],
    }


def fixed_x_frontier(
    instance: dict[str, object],
    risk_data: dict[str, object],
    facility_decision: dict[int, int],
    budget: float,
    log_directory: Path,
    label: str,
) -> dict[str, object]:
    """Find the first robust-budget-feasible breakpoint for fixed facilities.

    The search first tests the risk-one endpoint, then uses monotone binary
    search over the finite breakpoint indices. It also evaluates the immediate
    predecessor so the returned feasible index is minimal and the outer method
    receives an actual scenario that witnesses failure below that index.

    Args:
        instance: Plain frozen instance dictionary.
        risk_data: Plain finite risk-table dictionary.
        facility_decision: Fixed binary facility decision.
        budget: Raw hard budget in cost units.
        log_directory: Directory receiving CPLEX text logs.
        label: Unique reference or outer-iteration log prefix.

    Returns:
        dict[str, object]: Exact feasible breakpoint and predecessor, actual
        worst scenario, all evaluated threshold records, and solver statistics.
        ``risk_index`` is ``None`` when the fixed design is infeasible even at
        the closed-end breakpoint.

    Raises:
        RuntimeError: If finite-threshold monotonicity is violated.
    """
    # --- Ordered Finite Frontier ---
    breakpoints = risk_data["breakpoints"]

    # Retain every tested threshold because predecessor certification may reuse the adjacent binary-search result.
    evaluations: dict[int, dict[str, object]] = {}
    statistics: list[dict[str, object]] = []

    # --- Closed-End Test ---
    # Risk one is the largest and therefore easiest threshold; infeasibility here eliminates the fixed design.
    high = len(breakpoints) - 1
    evaluations[high] = test_fixed_threshold(
        instance,
        risk_data,
        facility_decision,
        budget,
        high,
        log_directory,
        label,
    )
    # Analytical incompatible-pair results have no CPLEX statistic and must not create a fictitious solver row.
    if evaluations[high]["statistic"] is not None:
        statistics.append(evaluations[high]["statistic"])
    if evaluations[high]["classification"] == "UNRESOLVED":
        raise RuntimeError("The closed-end fixed-x threshold could not be classified from solver bounds.")
    if evaluations[high]["classification"] == "INFEASIBLE":
        # Return the closed-end infeasibility witness so outer scenario generation can still cut this design.
        return {
            "risk_index": None,
            "risk": None,
            "predecessor_index": high,
            "scenario": evaluations[high]["scenario"],
            "total_cost": evaluations[high]["total_cost"],
            "evaluations": evaluations,
            "solver_statistics": statistics,
        }

    # --- Monotone Binary Search ---
    # low is an implicit infeasible sentinel below index zero; high is always a proven feasible index.
    low = -1
    while high - low > 1:
        middle = (low + high) // 2
        # Strict bound contraction makes every binary-search midpoint new, so no cache guard is required here.
        evaluations[middle] = test_fixed_threshold(
            instance,
            risk_data,
            facility_decision,
            budget,
            middle,
            log_directory,
            label,
        )
        if evaluations[middle]["statistic"] is not None:
            statistics.append(evaluations[middle]["statistic"])
        if evaluations[middle]["classification"] == "UNRESOLVED":
            raise RuntimeError(
                f"Fixed-x threshold {middle} could not be classified from solver bounds."
            )
        # Feasibility is monotone nondecreasing as the admissible risk threshold increases.
        if evaluations[middle]["classification"] == "FEASIBLE":
            high = middle
        else:
            low = middle

    # --- Immediate Predecessor Certificate ---
    # The predecessor must be evaluated explicitly because binary search alone may skip the adjacent index.
    if high > 0 and high - 1 not in evaluations:
        evaluations[high - 1] = test_fixed_threshold(
            instance,
            risk_data,
            facility_decision,
            budget,
            high - 1,
            log_directory,
            label,
        )
        if evaluations[high - 1]["statistic"] is not None:
            statistics.append(evaluations[high - 1]["statistic"])
    if high > 0 and evaluations[high - 1]["classification"] != "INFEASIBLE":
        raise RuntimeError("Fixed-x threshold search violated predecessor monotonicity.")
    # Use the predecessor's actual scenario as the witness; use index zero only when no predecessor exists.
    witness_index = high if high == 0 else high - 1

    # Keep the feasible scenario separately for auditing while returning the predecessor witness for outer cuts.
    return {
        "risk_index": high,
        "risk": float(breakpoints[high]),
        "predecessor_index": high - 1 if high > 0 else None,
        "scenario": evaluations[witness_index]["scenario"],
        "total_cost": evaluations[witness_index]["total_cost"],
        "feasible_scenario": evaluations[high]["scenario"],
        "feasible_total_cost": evaluations[high]["total_cost"],
        "evaluations": evaluations,
        "solver_statistics": statistics,
    }


def test_master_threshold(
    instance: dict[str, object],
    risk_data: dict[str, object],
    active_scenarios: list[dict[int, int]],
    budget: float,
    threshold_index: int,
    log_directory: Path,
    facility_start: dict[int, int] | None,
    label: str,
) -> dict[str, object]:
    """Test one restricted-master breakpoint with a minimax-cost design MIP.

    After projecting the breakpoint, the function rejects any active scenario
    containing an incompatible pair. Otherwise it builds one shared binary
    facility design with a separate adaptive network for each active scenario.
    A normalized minimax epigraph is solved, reconstructed in raw cost units,
    and classified against the hard budget using the incumbent and lower bound.

    Args:
        instance: Plain frozen instance dictionary.
        risk_data: Plain finite risk-table dictionary.
        active_scenarios: Actual scenarios currently enforced by the master.
        budget: Raw hard budget in cost units.
        threshold_index: Position in the sorted finite breakpoint array.
        log_directory: Directory receiving CPLEX text logs.
        facility_start: Optional binary MIP start.
        label: Unique outer-iteration prefix for solver logs.

    Returns:
        dict[str, object]: Feasibility classification, binary design, maximum
        scenario cost, analytical projection, and optional solver statistics.

    Raises:
        RuntimeError: If the reconstructed primal objective disagrees with the
            accepted CPLEX solution.
    """
    # --- Threshold Projection and Budget Scaling ---
    threshold = float(risk_data["breakpoints"][threshold_index])
    projection = project_demands(instance, risk_data, threshold)
    pair_demands = projection["demands"]
    facility_count = int(instance["facility_count"])
    service_count = int(instance["service_count"])
    # Normalize the minimax objective by a positive effective budget to classify it against the exact value one.
    effective_budget = float(budget) + settings.MONETARY_RELATIVE_TOLERANCE * max(1.0, abs(float(budget)))

    # --- Analytical Incompatibility with an Active Scenario ---
    for scenario in active_scenarios:
        # Any missing pair makes this already-generated actual scenario infeasible without building a MIP.
        if any((service, int(scenario[service])) not in pair_demands for service in range(service_count)):
            return {
                "classification": "INFEASIBLE",
                "threshold_index": threshold_index,
                "threshold": threshold,
                "facility_decision": {},
                "maximum_total_cost": None,
                "projection": projection,
                "statistic": None,
            }

    # --- Shared Facility Design with Scenario-Adaptive Networks ---
    stage = f"{label}_master_threshold_{threshold_index:04d}"
    model = LinearModel()
    facility = add_facilities(model, instance)
    normalized_worst_cost = model.variable("normalized_worst_cost", cost=1)
    if facility_start is not None:
        # Submit the binary vector as a partial MIP start, leaving all scenario flows free.
        model.start = {column: int(facility_start.get(i, 0)) for i, column in facility.items()}
    fixed_cost_terms = [(column, float(instance["fixed_cost"][i])) for i, column in facility.items()]
    scenario_variables = []
    for index, scenario in enumerate(active_scenarios):
        demands = {s: pair_demands[s, c] for s, c in scenario.items()}
        allocation, spot, costs = add_network(model, instance, demands, facility_columns=facility, prefix=f"{index}_")
        scenario_variables.append((allocation, spot))
        # Scaling only the minimax epigraph preserves the prior effective-budget comparison.
        normalized_terms = [(column, cost / effective_budget) for column, cost in fixed_cost_terms + costs]
        model.row(f"normalized_cost_{index}", normalized_terms + [(normalized_worst_cost, -1)], "L", 0)

    # --- Accepted Optimum and Raw Cost Reconstruction ---
    statistic = solve_model(model, stage, log_directory)

    # Threshold classification requires an accepted minimization optimum under the common strict settings.
    if statistic["status"] != "OPTIMAL":
        raise RuntimeError(f"Restricted threshold master failed: {statistic['status']}")
    # Recover the binary facility incumbent and its raw fixed cost from model variables.
    decision = {index: int(round(model.values[facility[index]])) for index in range(facility_count)}
    fixed_cost = sum(
        float(instance["fixed_cost"][index]) * decision[index]
        for index in range(facility_count)
    )
    # Reconstruct one raw total cost per active scenario rather than relying only on the normalized epigraph.
    scenario_costs = []
    for allocation, spot in scenario_variables:
        # Use the same complete arc and spot coefficients that define the CPLEX objective constraints.
        recourse_cost = sum(
            float(instance["internal_unit_cost"][facility_index, service]) * float(model.values[variable])
            for (facility_index, service), variable in allocation.items()
        ) + sum(
            float(instance["spot_price"][service]) * float(model.values[variable])
            for service, variable in spot.items()
        )
        scenario_costs.append(fixed_cost + recourse_cost)
    # The maximum reconstructed total is the restricted minimax incumbent value in cost units.
    maximum_total_cost = max(scenario_costs)
    normalized_cost = maximum_total_cost / effective_budget
    # Verify the epigraph objective identity before using incumbent or bound for a certificate.
    if abs(normalized_cost - float(statistic["objective_value"])) > 1e-7:
        raise RuntimeError("Restricted threshold objective does not equal reconstructed maximum cost.")
    # For minimization, an incumbent at or below budget proves feasibility and a lower bound above proves infeasibility.
    normalized_bound = float(statistic["objective_bound"])
    if maximum_total_cost <= effective_budget:
        classification = "FEASIBLE"
    elif normalized_bound > 1.0:
        classification = "INFEASIBLE"
    else:
        # Any remaining numerical interval straddling one is rejected as unresolved.
        classification = "UNRESOLVED"

    # Expose a design only for proven feasibility; infeasible/unresolved incumbents are not valid outer candidates.
    return {
        "classification": classification,
        "threshold_index": threshold_index,
        "threshold": threshold,
        "facility_decision": decision if classification == "FEASIBLE" else {},
        "incumbent_facility_decision": decision,
        "maximum_total_cost": maximum_total_cost,
        "minimum_cost_bound": normalized_bound * effective_budget,
        "projection": projection,
        "statistic": statistic,
    }


def restricted_frontier(
    instance: dict[str, object],
    risk_data: dict[str, object],
    active_scenarios: list[dict[int, int]],
    budget: float,
    log_directory: Path,
    facility_start: dict[int, int] | None,
    label: str,
) -> dict[str, object]:
    """Find the exact restricted-master risk breakpoint.

    The routine verifies feasibility at the closed endpoint, locates the first
    feasible finite index by monotone binary search, and explicitly certifies
    its immediate infeasible predecessor. It returns the facility design from
    the minimal feasible restricted-master threshold.

    Args:
        instance: Plain frozen instance dictionary.
        risk_data: Plain finite risk-table dictionary.
        active_scenarios: Scenarios currently enforced in the master.
        budget: Raw hard budget in cost units.
        log_directory: Directory receiving CPLEX text logs.
        facility_start: Optional binary MIP start.
        label: Unique outer-iteration prefix for solver logs.

    Returns:
        dict[str, object]: First feasible breakpoint, its immediate predecessor,
        a feasible facility decision, threshold records, and solver statistics.

    Raises:
        RuntimeError: If no breakpoint is feasible or monotonicity fails.
    """
    # --- Ordered Restricted Frontier ---
    breakpoints = risk_data["breakpoints"]

    # Retain threshold results so the adjacent predecessor test can reuse an already evaluated midpoint.
    evaluations: dict[int, dict[str, object]] = {}
    statistics: list[dict[str, object]] = []

    # --- Closed-End Feasibility ---
    # The risk-one endpoint is the least restrictive projected demand and must admit a budget-feasible design.
    high = len(breakpoints) - 1
    evaluations[high] = test_master_threshold(
        instance,
        risk_data,
        active_scenarios,
        budget,
        high,
        log_directory,
        facility_start,
        label,
    )
    # Analytical incompatibility records have no solver statistics; ordinary endpoint tests do.
    if evaluations[high]["statistic"] is not None:
        statistics.append(evaluations[high]["statistic"])
    if evaluations[high]["classification"] == "UNRESOLVED":
        raise RuntimeError("The closed-end restricted master could not be classified from solver bounds.")
    if evaluations[high]["classification"] != "FEASIBLE":
        raise RuntimeError("Extension budget is infeasible even at the closed-end breakpoint.")

    # --- Monotone Binary Search ---
    # Maintain an implicit infeasible low sentinel and a proven feasible high index.
    low = -1
    while high - low > 1:
        middle = (low + high) // 2
        # Strict bound contraction makes every binary-search midpoint new, so evaluate it directly once.
        evaluations[middle] = test_master_threshold(
            instance,
            risk_data,
            active_scenarios,
            budget,
            middle,
            log_directory,
            facility_start,
            label,
        )
        if evaluations[middle]["statistic"] is not None:
            statistics.append(evaluations[middle]["statistic"])
        if evaluations[middle]["classification"] == "UNRESOLVED":
            raise RuntimeError(
                f"Restricted-master threshold {middle} could not be classified from solver bounds."
            )
        # Increasing risk can only weakly reduce projected demands, so feasibility is monotone in index.
        if evaluations[middle]["classification"] == "FEASIBLE":
            high = middle
        else:
            low = middle

    # --- Immediate Infeasible Predecessor ---
    # Explicitly evaluate the adjacent predecessor so the returned high index is certified minimal.
    if high > 0 and high - 1 not in evaluations:
        evaluations[high - 1] = test_master_threshold(
            instance,
            risk_data,
            active_scenarios,
            budget,
            high - 1,
            log_directory,
            facility_start,
            label,
        )
        if evaluations[high - 1]["statistic"] is not None:
            statistics.append(evaluations[high - 1]["statistic"])
    if high > 0 and evaluations[high - 1]["classification"] != "INFEASIBLE":
        raise RuntimeError("Restricted-master search violated predecessor monotonicity.")
    # Return the feasible high design and the full finite audit trail used to establish its predecessor.
    return {
        "risk_index": high,
        "risk": float(breakpoints[high]),
        "predecessor_index": high - 1 if high > 0 else None,
        "facility_decision": evaluations[high]["facility_decision"],
        "evaluations": evaluations,
        "solver_statistics": statistics,
    }


def solve_extension(
    instance: dict[str, object],
    risk_data: dict[str, object],
    budget: float,
    log_directory: Path,
    *,
    initialization: str,
    reference_x: dict[int, int] | None,
    reference_scenario: dict[int, int] | None,
) -> dict[str, object]:
    """Solve the hard-budget Extension by exact finite-breakpoint generation.

    Cold mode starts from a deterministic legal scenario; reference mode first
    screens the complete Original witness on the fixed-design frontier. Each
    outer iteration solves the current restricted frontier for a global lower
    index and the complete fixed-design frontier for a constructive upper
    index. A predecessor scenario is added when the indices differ. Equality
    certifies the optimal breakpoint, after which the function recovers the
    actual risk, integer allocation, spot procurement, and budget identity.

    Args:
        instance: Plain frozen instance dictionary.
        risk_data: Plain finite risk-table dictionary.
        budget: Raw hard budget in cost units.
        log_directory: Directory receiving all CPLEX text logs.
        initialization: Either ``cold`` or ``reference``.
        reference_x: Original facility design screened by the exact fixed-x
            frontier before it is used as a MIP start in reference mode.
        reference_scenario: Original actual worst scenario used as the first
            restricted-master scenario in reference mode.

    Returns:
        dict[str, object]: Certified risk, exact breakpoint bounds, facility
        design, actual worst scenario, selected levels, integer recovery,
        threshold/outer traces, per-threshold facility designs and actual
        fixed-oracle witnesses, and flat solver statistics. Analytical master
        infeasibility has an empty design and is reconstructed from the active
        generated scenarios rather than a fictitious solver call.

    Raises:
        ValueError: If the budget or initialization is invalid.
        RuntimeError: If a solver stage fails or index-based global bounds do
            not close.
    """
    # --- Public Input Validation ---
    if not math.isfinite(float(budget)) or float(budget) <= 0.0:
        raise ValueError("Extension budget must be finite and positive.")
    if initialization not in {"cold", "reference"}:
        raise ValueError("initialization must be 'cold' or 'reference'.")
    if initialization == "reference" and (reference_x is None or reference_scenario is None):
        # Reference mode is valid only when both parts of the certified Original witness are available.
        raise ValueError(
            "Reference initialization requires both an Original facility design and worst scenario."
        )
    # --- Finite Frontier and Initial Restricted Scenario Set ---
    started = perf_counter()
    service_count = int(instance["service_count"])
    facility_count = int(instance["facility_count"])
    # The Extension objective is searched only over sorted finite risk breakpoints from the prepared table.
    breakpoints = risk_data["breakpoints"]
    if initialization == "reference":
        # The validation above guarantees a complete Original witness before constructing reference state.
        active_scenarios = [dict(reference_scenario)]
        facility_start = dict(reference_x)
    else:
        # Cold mode begins from the deterministic legal light-preferred scenario with no facility start.
        active_scenarios = [default_scenario(instance)]
        facility_start = None
    # Immutable catalog-level signatures detect repeated separating witnesses across outer iterations.
    signatures = {
        tuple(active_scenarios[0][service] for service in range(service_count))
    }
    # Keep separate traces for outer index closure, restricted-master thresholds, and fixed-x thresholds.
    trace: list[dict[str, object]] = []
    master_threshold_trace: list[dict[str, object]] = []
    fixed_threshold_trace: list[dict[str, object]] = []
    threshold_certificates: list[dict[str, object]] = []
    statistics: list[dict[str, object]] = []
    # Indices, rather than floating values, make exact finite-frontier bound closure unambiguous.
    best_upper_index: int | None = None
    best_x: dict[int, int] = {}
    best_scenario: dict[int, int] = {}
    lower_index: int | None = None

    # --- Exact Reference Screening, Not Merely a MIP Start ---
    if initialization == "reference":
        # Screen the Original design on the complete fixed-x frontier before accepting any reference upper bound.
        reference = fixed_x_frontier(
            instance,
            risk_data,
            reference_x,
            budget,
            log_directory,
            "extension_reference",
        )
        # Preserve every actual CPLEX call made during reference screening in the common runtime evidence.
        statistics.extend(reference["solver_statistics"])
        for index, record in reference["evaluations"].items():
            threshold_certificates.append({
                "family": "fixed", "outer_iteration": 0, "threshold_index": index,
                "facility_decision": dict(reference_x), "scenario": dict(record["scenario"]),
            })
            # Mark reference screening as outer iteration zero so it cannot be confused with scenario generation.
            fixed_threshold_trace.append(
                {
                    "outer_iteration": 0,
                    "threshold_index": index,
                    "threshold": record["threshold"],
                    "classification": record["classification"],
                    "total_cost": record["total_cost"],
                    "total_cost_bound": record.get("total_cost_bound"),
                }
            )
        if reference["risk_index"] is not None:
            # A feasible screened design supplies a valid global upper index and candidate facility decision.
            best_upper_index = int(reference["risk_index"])
            best_x = dict(reference_x)
            best_scenario = dict(reference["scenario"])
        # Crucially add the actual infeasible-predecessor witness, not the feasible endpoint scenario or a group label.
        reference_witness = dict(reference["scenario"])
        reference_signature = tuple(
            reference_witness[service] for service in range(service_count)
        )
        if reference_signature not in signatures:
            # Avoid duplicating the Original starting scenario when it already equals the predecessor witness.
            active_scenarios.append(reference_witness)
            signatures.add(reference_signature)

    # --- Exact Outer Scenario Generation ---
    for iteration in range(1, settings.MAX_OUTER_ITERATIONS + 1):
        # The restricted frontier returns the minimum risk index feasible for the current actual scenario subset.
        master = restricted_frontier(
            instance,
            risk_data,
            active_scenarios,
            budget,
            log_directory,
            facility_start,
            f"extension_outer_{iteration:03d}",
        )
        statistics.extend(master["solver_statistics"])

        # This restricted optimum is a valid global lower index because omitted scenarios can only worsen feasibility.
        lower_index = int(master["risk_index"])
        for index, record in master["evaluations"].items():
            threshold_certificates.append({
                "family": "master", "outer_iteration": iteration, "threshold_index": index,
                "facility_decision": dict(record.get("incumbent_facility_decision", record["facility_decision"])),
                "scenario": {},
            })
            # Record all tested master breakpoints, including the immediate infeasible predecessor.
            master_threshold_trace.append(
                {
                    "outer_iteration": iteration,
                    "threshold_index": index,
                    "threshold": record["threshold"],
                    "classification": record["classification"],
                    "maximum_total_cost": record["maximum_total_cost"],
                    "minimum_cost_bound": record.get("minimum_cost_bound"),
                }
            )
        # Separate the restricted-master design against the complete grouped uncertainty set.
        candidate_x = dict(master["facility_decision"])
        separation = fixed_x_frontier(
            instance,
            risk_data,
            candidate_x,
            budget,
            log_directory,
            f"extension_outer_{iteration:03d}",
        )
        statistics.extend(separation["solver_statistics"])
        for index, record in separation["evaluations"].items():
            threshold_certificates.append({
                "family": "fixed", "outer_iteration": iteration, "threshold_index": index,
                "facility_decision": dict(candidate_x), "scenario": dict(record["scenario"]),
            })
            # Fixed-x records document the complete-oracle classification for each tested threshold.
            fixed_threshold_trace.append(
                {
                    "outer_iteration": iteration,
                    "threshold_index": index,
                    "threshold": record["threshold"],
                    "classification": record["classification"],
                    "total_cost": record["total_cost"],
                    "total_cost_bound": record.get("total_cost_bound"),
                }
            )
        # A fixed-x feasible frontier index is a constructive global upper bound for the Extension objective.
        candidate_upper_index = separation["risk_index"]
        if candidate_upper_index is not None:
            candidate_upper_index = int(candidate_upper_index)
            if candidate_upper_index < lower_index:
                # A complete-oracle upper index below the restricted lower index indicates an invalid certificate.
                raise RuntimeError("Extension fixed-x risk is below the restricted-master lower bound.")
            if best_upper_index is None or candidate_upper_index < best_upper_index:
                # Retain the best constructive design and its predecessor actual-scenario witness.
                best_upper_index = candidate_upper_index
                best_x = candidate_x
                best_scenario = dict(separation["scenario"])
        # Persist index-valued global bounds so equality means exact finite-frontier closure.
        trace.append(
            {
                "iteration": iteration,
                "scenario_count": len(active_scenarios),
                "lower_bound_index": lower_index,
                "lower_bound": float(breakpoints[lower_index]),
                "candidate_upper_index": candidate_upper_index,
                "global_upper_index": best_upper_index,
                "global_upper_bound": (
                    float(breakpoints[best_upper_index]) if best_upper_index is not None else None
                ),
            }
        )
        # Matching lower and upper indices certify optimal risk even when adjacent floating breakpoints are close.
        if best_upper_index is not None and lower_index == best_upper_index:
            break

        # The separator returns the actual predecessor scenario that invalidates the candidate at a lower index.
        witness = dict(separation["scenario"])
        signature = tuple(witness[service] for service in range(service_count))
        if signature in signatures:
            # A duplicate witness with an open index gap means scenario generation cannot make valid progress.
            raise RuntimeError("Extension separator returned a duplicate violated scenario.")
        active_scenarios.append(witness)
        signatures.add(signature)
        # Reuse the current candidate only as the next restricted-master MIP start; it adds no constraint.
        facility_start = candidate_x
    else:
        raise RuntimeError("Extension reached the outer-iteration limit without index closure.")

    # --- Integer Recovery at the Certified Risk ---
    # Reaching this phase already proves index equality because every nonclosing loop exit raises above.
    # Reproject all configuration pairs at the certified breakpoint for final scenario and network recovery.
    projection = project_demands(instance, risk_data, float(breakpoints[best_upper_index]))

    # Recover the maximum required-risk value actually used by the saved worst scenario and its selected levels.
    realized_risk = max(
        float(
            risk_data["values"][
                service,
                int(best_scenario[service]),
                int(projection["selected_levels"][service, int(best_scenario[service])]),
            ]
        )
        for service in range(service_count)
    )
    # Map the realized value back to the frozen breakpoint index to guard against an inconsistent scenario witness.
    realized_index = {
        float(value): index for index, value in enumerate(breakpoints)
    }.get(realized_risk)
    if realized_index != best_upper_index:
        raise RuntimeError(
            "Extension actual-scenario recovery does not reproduce the certified risk breakpoint."
        )
    # Solve explicit integer allocation and spot procurement for the certified design and actual scenario.
    recourse = solve_network_recourse(
        instance,
        best_x,
        best_scenario,
        projection["demands"],
        "extension_integer_recovery",
        log_directory,
    )
    statistics.append(recourse["statistic"])
    # Reconstruct fixed plus all recourse components under the same complete budget cost structure.
    fixed_cost = sum(
        float(instance["fixed_cost"][index]) * best_x[index]
        for index in range(facility_count)
    )
    total_cost = fixed_cost + float(recourse["total_recourse_cost"])
    # Apply the same comparison-only tolerance used by all threshold classifiers.
    effective_budget = float(budget) + settings.MONETARY_RELATIVE_TOLERANCE * max(1.0, abs(float(budget)))
    if total_cost > effective_budget:
        raise RuntimeError("Extension integer recovery exceeds the effective hard budget.")
    # Return one plain contract containing exact risk bounds, recovered decisions, traces, and solver statistics.
    return {
        "summary": {
            "model": "Extension",
            "case_id": instance["case_id"],
            "variant": instance["variant"],
            "initialization": initialization,
            "status": "OPTIMAL_CERTIFIED",
            "certified": True,
            "objective_risk": float(breakpoints[best_upper_index]),
            "actual_scenario_risk": realized_risk,
            "lower_bound": float(breakpoints[lower_index]),
            "upper_bound": float(breakpoints[best_upper_index]),
            "lower_bound_index": lower_index,
            "upper_bound_index": best_upper_index,
            "budget": float(budget),
            "budget_tolerance": effective_budget - float(budget),
            "effective_budget": effective_budget,
            "total_cost": total_cost,
            "budget_slack": effective_budget - total_cost,
            "fixed_facility_cost": fixed_cost,
            "internal_provisioning_cost": recourse["internal_cost"],
            "distance_delay_weighted_cost": recourse["distance_cost"],
            "spot_procurement_cost": recourse["spot_cost"],
            "outer_iterations": len(trace),
            "threshold_checks": len(fixed_threshold_trace),
            "master_threshold_checks": len(master_threshold_trace),
            "runtime_seconds": perf_counter() - started,
            "solver_threads": settings.SOLVER_THREADS,
        },
        "facility_decision": best_x,
        "worst_scenario": best_scenario,
        "configuration_names": instance["configuration_names"],
        "selected_levels": projection["selected_levels"],
        "pair_demands": projection["demands"],
        "allocation": recourse["allocation"],
        "spot": recourse["spot"],
        "outer_trace": trace,
        "master_threshold_trace": master_threshold_trace,
        "fixed_threshold_trace": fixed_threshold_trace,
        "threshold_certificates": threshold_certificates,
        "generated_scenarios": active_scenarios,
        "solver_statistics": statistics,
    }
