"""Solve the fixed-risk Original model and its exact worst-cost separator."""

from __future__ import annotations

import math
import json
from pathlib import Path
from time import perf_counter

from .backend import LinearModel

from . import settings
from .solver_core import (
    add_facilities,
    add_network,
    default_scenario,
    project_demands,
    solve_model,
    solve_network_recourse,
)


def solve_worst_cost(
    instance: dict[str, object],
    facility_decision: dict[int, int],
    pair_demands: dict[tuple[int, int], int],
    stage: str,
    log_directory: Path,
) -> dict[str, object]:
    """Solve the exact grouped worst-configuration recourse oracle.

    The oracle partitions each service into reachable light and heavy groups,
    keeps the largest-demand configuration as each group's actual witness, and
    allocates the remaining Gamma budget with binary heavy choices. It solves
    the fixed-design network dual and returns both the maximizing scenario and
    the incumbent/bound pair needed for one-sided certification.

    Args:
        instance: Plain frozen instance dictionary.
        facility_decision: Binary first-stage facility decision.
        pair_demands: Finite VM requirement for every selectable
            service/configuration pair.
        stage: Unique solver stage identifier.
        log_directory: Directory receiving the CPLEX text log.

    Returns:
        dict[str, object]: Accepted worst recourse cost, actual configuration
        scenario, heavy-group choices, and flat solver statistics.

    Raises:
        ValueError: If gamma is smaller than the number of forced-heavy
            services or a selectable pair has no finite demand.
        RuntimeError: If the grouped oracle is not accepted as optimal.
    """
    # --- Fixed-Design Oracle Domain ---
    service_count = int(instance["service_count"])

    # Only open facilities contribute capacity-dual variables in the fixed-x network dual.
    open_facilities = [
        facility
        for facility in range(int(instance["facility_count"]))
        if int(facility_decision[facility]) == 1
    ]

    # --- Exact Light/Heavy Demand Representatives ---
    # The grouped oracle needs one maximum-demand witness for every reachable service group.
    optional_services: list[int] = []
    selected_group: dict[int, str] = {}
    group_demand: dict[tuple[int, str], int] = {}
    group_witness: dict[tuple[int, str], int] = {}
    # A service is forced heavy when its configuration set contains no light configuration.
    forced_heavy_services = [
        service
        for service in range(service_count)
        if not (
            set(instance["configuration_sets"][service])
            - set(instance["heavy_configurations"][service])
        )
    ]
    # Reserve uncertainty-budget units for forced-heavy services before optimizing optional choices.
    remaining_gamma = int(instance["gamma"]) - len(forced_heavy_services)
    if remaining_gamma < 0:
        raise ValueError("Forced-heavy services exceed gamma.")
    for service in range(service_count):
        # Partition the frozen configuration domain using the service-specific heavy set.
        configurations = tuple(instance["configuration_sets"][service])
        heavy_set = set(instance["heavy_configurations"][service])
        light = tuple(configuration for configuration in configurations if configuration not in heavy_set)
        heavy = tuple(configuration for configuration in configurations if configuration in heavy_set)
        # Fix deterministic groups when one side is absent or no optional heavy budget remains.
        if not light:
            selected_group[service] = "heavy"
        elif not heavy:
            selected_group[service] = "light"
        elif remaining_gamma == 0:
            selected_group[service] = "light"
        else:
            # Services with both groups and remaining budget receive one binary heavy-choice variable.
            optional_services.append(service)
            selected_group[service] = "light"
        for name, group in (("light", light), ("heavy", heavy)):
            # Empty or unreachable groups cannot affect the grouped maximization and need no representative.
            if not group:
                continue
            if name == "heavy" and service not in forced_heavy_services and service not in optional_services:
                continue
            # Every reachable configuration must have a finite demand from the fixed Original risk projection.
            missing = [configuration for configuration in group if (service, configuration) not in pair_demands]
            if missing:
                raise ValueError(f"Missing projected demands for service {service}: {missing}")
            # Recourse is monotone in demand, so the largest-demand configuration is exact within each group.
            witness = max(group, key=lambda configuration: (pair_demands[service, configuration], -configuration))
            group_witness[service, name] = int(witness)
            group_demand[service, name] = int(pair_demands[service, witness])
    # --- Compact Fixed-x Network Dual ---
    model = LinearModel()
    model.maximize = True
    maximum_spot_price = max(float(value) for value in instance["spot_price"])
    capacity_dual = {
        i: model.variable(f"lambda_{i}", upper=maximum_spot_price, cost=-float(instance["capacity"][i]))
        for i in open_facilities
    }
    demand_dual = {s: model.variable(f"rho_{s}", upper=instance["spot_price"][s]) for s in range(service_count)}
    heavy_choice = {s: model.variable(f"heavy_{s}", "B") for s in optional_services}
    model.row("heavy_budget", ((v, 1) for v in heavy_choice.values()), "L", remaining_gamma)
    for s in range(service_count):
        rho = demand_dual[s]
        for i in instance["eligible_facilities"][s]:
            if i in capacity_dual:
                model.row(f"arc_{i}_{s}", [(capacity_dual[i], -1), (rho, 1)], "L", instance["internal_unit_cost"][i, s])
        if s not in heavy_choice:
            model.objective[rho] = float(group_demand[s, selected_group[s]])
            continue
        # The binary product chi = rho * heavy interpolates the light and heavy demand coefficients.
        upper = float(instance["spot_price"][s])
        heavy = heavy_choice[s]
        model.objective[rho] = float(group_demand[s, "light"])
        product = model.variable(f"chi_{s}", upper=upper, cost=group_demand[s, "heavy"] - group_demand[s, "light"])
        model.row(f"chi_rho_{s}", [(product, 1), (rho, -1)], "L", 0)
        model.row(f"chi_binary_{s}", [(product, 1), (heavy, -upper)], "L", 0)
        model.row(f"chi_lower_{s}", [(product, 1), (rho, -1), (heavy, -upper)], "G", -upper)
    statistic = solve_model(model, stage, log_directory)

    # The separator needs an exact maximizing incumbent and bound before it can support a global certificate.
    if statistic["status"] != "OPTIMAL":
        raise RuntimeError(f"Grouped worst-cost oracle did not solve to optimality: {statistic['status']}")

    # --- Actual Configuration Witness ---
    # Convert group choices back to real catalog configurations; grouped labels are never used as scenario cuts.
    scenario: dict[int, int] = {}
    heavy_flags: dict[int, int] = {}
    for service in range(service_count):
        if service in optional_services and model.values[heavy_choice[service]] > 0.5:
            # A binary heavy choice selects the previously stored maximum-demand heavy witness.
            selected_group[service] = "heavy"
        scenario[service] = group_witness[service, selected_group[service]]
        heavy_flags[service] = int(selected_group[service] == "heavy")
    # Return both incumbent objective and maximization bound because they serve different certificate directions.
    return {
        "worst_recourse_cost": float(statistic["objective_value"]),
        "worst_recourse_bound": float(statistic["objective_bound"]),
        "scenario": scenario,
        "heavy_flags": heavy_flags,
        "statistic": statistic,
    }


def solve_original(
    instance: dict[str, object],
    risk_data: dict[str, object],
    log_directory: Path,
) -> dict[str, object]:
    """Solve the original DRO problem through the shared cost CCG engine.

    Args:
        instance: Frozen planning instance.
        risk_data: Exact DRO risk table.
        log_directory: Destination for solver logs.

    Returns:
        dict[str, object]: The existing Original result and certificate schema.
    """
    projection = project_demands(instance, risk_data, float(instance["epsilon0"]))
    return solve_cost_ccg(instance, projection, log_directory)


def solve_cost_ccg(
    instance: dict[str, object],
    projection: dict[str, object],
    log_directory: Path,
    *,
    method: str = "Original",
    checkpoint_directory: Path | None = None,
) -> dict[str, object]:
    """Solve a fixed-risk demand projection by exact scenario generation.

    The supplied projection fixes one demand per service/configuration pair.
    Each outer iteration solves a restricted master
    over generated actual scenarios, uses its bound as the global lower bound,
    and separates the candidate design with the complete grouped oracle. The
    loop closes when the master bound meets the best constructive upper bound;
    a final integer network solve then recovers allocation, spot procurement,
    and the four-part cost identity.

    Args:
        instance: Plain frozen instance dictionary.
        projection: Mapping with demands, selected_levels, and invalid_pairs.
        log_directory: Directory receiving all CPLEX text logs.
        method: Method label saved in the terminal summary.
        checkpoint_directory: Optional destination for one complete JSON
            certificate snapshot after each master/separator iteration.

    Returns:
        dict[str, object]: Certified solution containing summary values,
        facility decisions, worst scenario, projected levels, integer recourse,
        outer trace, generated scenarios, per-iteration candidate designs and
        actual separator scenarios, and flat solver statistics. The complete
        stage records are serialized for independent reconstruction of both
        global bound directions.

    Raises:
        RuntimeError: If a risk pair is incompatible, a solver stage fails, a
            duplicate violated scenario appears, or global bounds do not close.
    """
    # --- Fixed-Risk Projection and Initial Scenario ---
    started = perf_counter()

    # The caller checks reachability before including a pair in invalid_pairs.
    if projection["invalid_pairs"]:
        raise RuntimeError(f"Original epsilon0 leaves incompatible pairs: {projection['invalid_pairs']}")
    pair_demands = projection["demands"]
    service_count = int(instance["service_count"])
    facility_count = int(instance["facility_count"])
    # Begin with one deterministic legal scenario and track immutable signatures for duplicate-cut detection.
    active_scenarios = [default_scenario(instance)]
    signatures = {tuple(active_scenarios[0][service] for service in range(service_count))}
    trace: list[dict[str, object]] = []
    outer_certificates: list[dict[str, object]] = []
    statistics: list[dict[str, object]] = []
    # Global bounds are updated across candidate designs rather than inferred from one restricted master.
    best_x: dict[int, int] = {}
    best_scenario: dict[int, int] = {}
    upper_bound = math.inf
    lower_bound = -math.inf

    # --- Finite C&CG Loop ---
    for iteration in range(1, settings.MAX_OUTER_ITERATIONS + 1):
        # Rebuild the transparent restricted master from all currently generated actual scenarios.
        stage = f"original_master_{iteration:03d}"
        model = LinearModel()
        facility = add_facilities(model, instance)
        for i, column in facility.items():
            model.objective[column] = float(instance["fixed_cost"][i])
        eta = model.variable("worst_recourse", cost=1)
        for index, scenario in enumerate(active_scenarios):
            demands = {s: pair_demands[s, c] for s, c in scenario.items()}
            _, _, costs = add_network(model, instance, demands, facility_columns=facility, prefix=f"{index}_")
            model.row(f"recourse_{index}", costs + [(eta, -1)], "L", 0)

        # --- Restricted Lower Bound and Exact Fixed-x Separation ---
        master_stat = solve_model(model, stage, log_directory)
        statistics.append(master_stat)
        if master_stat["status"] != "OPTIMAL":
            raise RuntimeError(f"Original restricted master failed: {master_stat['status']}")
        # Recover the binary incumbent only after accepted optimality; the minimization bound updates global LB.
        candidate_x = {index: int(round(model.values[facility[index]])) for index in range(facility_count)}
        lower_bound = max(lower_bound, float(master_stat["objective_bound"]))

        # The exact fixed-x oracle maximizes minimum recourse over the complete grouped uncertainty set.
        separator = solve_worst_cost(
            instance,
            candidate_x,
            pair_demands,
            f"original_separator_{iteration:03d}",
            log_directory,
        )
        statistics.append(separator["statistic"])
        outer_certificates.append({
            "iteration": iteration,
            "facility_decision": dict(candidate_x),
            "scenario": dict(separator["scenario"]),
        })
        # Fixed design cost plus the MAX-oracle bound is a valid upper bound for this candidate design.
        fixed_cost = sum(
            float(instance["fixed_cost"][index]) * candidate_x[index]
            for index in range(facility_count)
        )
        # Use the oracle bound for certification and retain its actual incumbent scenario as the constructive cut.
        candidate_upper = fixed_cost + float(separator["worst_recourse_bound"])
        if candidate_upper < upper_bound:
            upper_bound = candidate_upper
            best_x = candidate_x
            best_scenario = dict(separator["scenario"])
        # A materially negative signed gap would reveal an invalid bound direction or numerical inconsistency.
        signed_gap = upper_bound - lower_bound
        if signed_gap < -settings.ORIGINAL_GAP_TOLERANCE:
            raise RuntimeError(f"Original global bounds reversed: LB={lower_bound}, UB={upper_bound}")
        # Persist certificate progress at one row per completed master/separator iteration.
        trace.append(
            {
                "iteration": iteration,
                "scenario_count": len(active_scenarios),
                "lower_bound": min(lower_bound, upper_bound),
                "upper_bound": upper_bound,
                "absolute_gap": max(0.0, signed_gap),
                "candidate_fixed_cost": fixed_cost,
                "candidate_worst_recourse": separator["worst_recourse_cost"],
                "candidate_worst_recourse_bound": separator["worst_recourse_bound"],
            }
        )
        if checkpoint_directory is not None:
            checkpoint_directory.mkdir(parents=True, exist_ok=True)
            snapshot = {
                "method": method,
                "iteration": iteration,
                "active_scenarios": active_scenarios,
                "outer_trace": trace,
                "outer_certificates": outer_certificates,
                "solver_statistics": statistics,
                "best_facility_decision": best_x,
                "best_scenario": best_scenario,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
            }
            destination = checkpoint_directory / f"iteration_{iteration:03d}.json"
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            temporary.replace(destination)
        # Closed global bounds certify the saved best design and stop before adding a redundant scenario.
        if signed_gap <= settings.ORIGINAL_GAP_TOLERANCE:
            break

        # A violated scenario must be new; a duplicate with an open gap would invalidate finite C&CG progress.
        signature = tuple(separator["scenario"][service] for service in range(service_count))
        if signature in signatures:
            raise RuntimeError("Original separator returned a duplicate violated scenario.")
        # Append the actual catalog-level witness returned by the grouped oracle, never a group label surrogate.
        active_scenarios.append(dict(separator["scenario"]))
        signatures.add(signature)
    else:
        raise RuntimeError("Original model reached the outer-iteration limit without certification.")

    # --- Explicit Integer Final Recourse ---
    # Reuse the immutable fixed-risk projection computed before the loop; neither epsilon0 nor pair demands changed.
    recourse = solve_network_recourse(
        instance,
        best_x,
        best_scenario,
        pair_demands,
        "original_integer_recovery",
        log_directory,
    )
    statistics.append(recourse["statistic"])
    # Reconstruct the complete Original objective from the certified design and integer network decisions.
    fixed_cost = sum(
        float(instance["fixed_cost"][index]) * best_x[index]
        for index in range(facility_count)
    )
    objective = fixed_cost + float(recourse["total_recourse_cost"])
    # Network integrality requires integer recovery to equal the certified continuous-recourse upper bound.
    if abs(objective - upper_bound) > settings.ORIGINAL_GAP_TOLERANCE:
        raise RuntimeError("Original integer recovery does not equal the certified upper bound.")
    # Return one plain result contract shared by run.py serialization and downstream Extension initialization.
    return {
        "summary": {
            "model": method,
            "case_id": instance["case_id"],
            "variant": instance["variant"],
            "status": "OPTIMAL_CERTIFIED",
            "certified": True,
            "objective_value": objective,
            "lower_bound": min(lower_bound, upper_bound),
            "upper_bound": upper_bound,
            "absolute_gap": max(0.0, upper_bound - lower_bound),
            "outer_iterations": len(trace),
            "scenario_count": len(active_scenarios),
            "fixed_facility_cost": fixed_cost,
            "internal_provisioning_cost": recourse["internal_cost"],
            "distance_delay_weighted_cost": recourse["distance_cost"],
            "spot_procurement_cost": recourse["spot_cost"],
            "runtime_seconds": perf_counter() - started,
            "solver_threads": settings.SOLVER_THREADS,
        },
        "facility_decision": best_x,
        "worst_scenario": best_scenario,
        "configuration_names": instance["configuration_names"],
        "selected_levels": projection["selected_levels"],
        "pair_demands": pair_demands,
        "allocation": recourse["allocation"],
        "spot": recourse["spot"],
        "outer_trace": trace,
        "outer_certificates": outer_certificates,
        "generated_scenarios": active_scenarios,
        "solver_statistics": statistics,
    }
