"""Provide shared CPLEX and network-recourse operations for both models."""

from __future__ import annotations

from pathlib import Path

from .backend import LinearModel, solve_model


def add_facilities(model: LinearModel, instance: dict) -> dict[int, int]:
    """Add binary opening decisions and the minimum-open-facility restriction."""
    columns = {i: model.variable(f"x_{i}", "B") for i in range(instance["facility_count"])}
    model.row("minimum_open_facilities", ((v, 1) for v in columns.values()), "G", instance["minimum_open_facilities"])
    return columns


def add_network(model, instance, demands, *, fixed_design=None, facility_columns=None, prefix="", integer=False):
    """Add one network with eligible internal flows and service-specific spot purchases.

    Args:
        model: Stage receiving columns and rows.
        instance: Frozen capacities, eligible arcs and complete unit costs.
        demands: Realized demand per service in the scenario.
        fixed_design: Complete binary facility decision for fixed-design recourse.
        facility_columns: Opening columns for a design optimization master.
        prefix: Scenario prefix distinguishing copies of the network.
        integer: Whether both internal and spot flows must be integral.

    Returns:
        Internal and spot column dictionaries and the complete recourse-cost terms.

    Raises:
        ValueError: If neither or both forms of facility decision are supplied.
    """
    if (fixed_design is None) == (facility_columns is None):
        raise ValueError("Supply exactly one of fixed_design and facility_columns.")
    kind = "I" if integer else "C"
    services = range(instance["service_count"])
    allocation = {(int(i), s): model.variable(f"w_{prefix}{i}_{s}", kind)
                  for s in services for i in instance["eligible_facilities"][s]}
    spot = {s: model.variable(f"spot_{prefix}{s}", kind) for s in services}
    costs = [(column, instance["internal_unit_cost"][i, s]) for (i, s), column in allocation.items()]
    costs.extend((column, instance["spot_price"][s]) for s, column in spot.items())
    for i in range(instance["facility_count"]):
        terms = [(allocation[i, s], 1) for s in services if (i, s) in allocation]
        capacity = int(instance["capacity"][i])
        if facility_columns is None:
            rhs = capacity * fixed_design[i]
        else:
            terms.append((facility_columns[i], -capacity))
            rhs = 0
        model.row(f"capacity_{prefix}{i}", terms, "L", rhs)
    for s in services:
        terms = [(allocation[int(i), s], 1) for i in instance["eligible_facilities"][s]]
        model.row(f"demand_{prefix}{s}", terms + [(spot[s], 1)], "G", demands[s])
    return allocation, spot, costs


def project_demands(
    instance: dict[str, object],
    risk_data: dict[str, object],
    threshold: float,
) -> dict[str, object]:
    """Map one risk threshold to minimum compatible VM requirements.

    For every service/configuration pair, the function filters backup levels by
    the risk threshold and selects the compatible level with minimum VM demand.
    Risk and level break ties deterministically. Pairs without a compatible
    level are returned separately for analytical infeasibility checks.

    Args:
        instance: Plain frozen instance dictionary.
        risk_data: Plain finite risk-table dictionary.
        threshold: Candidate risk breakpoint in the closed interval [0, 1].

    Returns:
        dict[str, object]: Pair-level minimum demands, selected levels, and
        service/configuration pairs that have no compatible level.

    Raises:
        ValueError: If the threshold lies outside [0, 1] or a risk-table domain
            is missing.
    """
    # --- Threshold and Lookup Domains ---
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("Risk threshold must lie in [0, 1].")

    # Local aliases make the configuration-level projection formula visible inside the nested loop.
    values = risk_data["values"]
    levels = risk_data["levels"]
    level_demands = risk_data["level_demands"]
    demands: dict[tuple[int, int], int] = {}
    selected_levels: dict[tuple[int, int], int] = {}
    invalid_pairs: list[tuple[int, int]] = []

    # --- Configuration-Level Analytical Projection ---
    for service in range(int(instance["service_count"])):
        for configuration in instance["configuration_sets"][service]:
            # Pair identity is service-specific even when two services select the same catalog configuration.
            pair = service, int(configuration)
            if pair not in levels:
                raise ValueError(f"Risk table is missing service/configuration pair {pair}.")
            # A level is compatible exactly when its required risk does not exceed the candidate threshold.
            compatible = [
                level
                for level in levels[pair]
                if float(values[service, int(configuration), level]) <= float(threshold)
            ]
            if not compatible:
                # Retain incompatibility explicitly; callers use it as an analytical infeasibility certificate.
                invalid_pairs.append(pair)
                continue
            # Minimize VM demand first, then risk and level to make ties deterministic and value-exact.
            selected = min(
                compatible,
                key=lambda level: (
                    int(level_demands[service, level]),
                    float(values[service, int(configuration), level]),
                    int(level),
                ),
            )
            # Store both projected demand and the witness level used later in readable service outputs.
            demands[pair] = int(level_demands[service, selected])
            selected_levels[pair] = int(selected)
    # Sorting invalid pairs makes certificates stable across dictionary insertion order.
    return {
        "demands": demands,
        "selected_levels": selected_levels,
        "invalid_pairs": tuple(sorted(invalid_pairs)),
    }


def default_scenario(instance: dict[str, object]) -> dict[int, int]:
    """Choose one deterministic legal scenario with minimum heavy usage.

    Args:
        instance: Plain frozen instance dictionary.

    Returns:
        dict[int, int]: One selected configuration per service.

    Raises:
        ValueError: If forced-heavy services exceed the uncertainty budget.
    """
    # --- Deterministic Legal Seed Scenario ---
    scenario: dict[int, int] = {}
    heavy_count = 0

    # --- Light Configuration Whenever Available ---
    for service in range(int(instance["service_count"])):
        # A service is forced heavy only when its selected configuration set contains no light member.
        configurations = tuple(instance["configuration_sets"][service])
        heavy = set(instance["heavy_configurations"][service])
        light = tuple(value for value in configurations if value not in heavy)
        # The minimum catalog ID provides a reproducible seed without claiming it is worst or best.
        selected = int(min(light or configurations))
        scenario[service] = selected
        heavy_count += int(selected in heavy)
    # Gamma counts heavy services globally, so too many forced-heavy services make the uncertainty set empty.
    if heavy_count > int(instance["gamma"]):
        raise ValueError("Forced-heavy services exceed gamma.")
    return scenario


def solve_network_recourse(
    instance: dict[str, object],
    facility_decision: dict[int, int],
    scenario: dict[int, int],
    pair_demands: dict[tuple[int, int], int],
    stage: str,
    log_directory: Path,
) -> dict[str, object]:
    """Solve adaptive internal allocation and spot procurement for fixed x,u.

    The function builds an integer minimum-cost network on eligible internal
    arcs for the supplied facility design and actual scenario. Facility
    capacities couple service allocations, while service-specific spot
    variables provide complete recourse. After optimization, the combined arc
    objective is split into provisioning, distance/delay, and spot components
    and checked against the solver objective.

    Args:
        instance: Plain frozen instance dictionary.
        facility_decision: Binary first-stage decision by facility.
        scenario: Actual configuration by service.
        pair_demands: Minimum VM requirement by service/configuration.
        stage: Unique solver stage identifier.
        log_directory: Directory receiving the CPLEX text log.

    Returns:
        dict[str, object]: statistic (flat solver record), allocation
        ((facility, service) -> VM count), spot (service -> VM count),
        internal_cost, distance_cost, spot_cost, and total_recourse_cost
        (floats in instance cost units). Positive recovered flows are retained
        as floats until the serializer checks and rounds integer decisions;
        fixed facility cost is added by the model caller.

    Raises:
        RuntimeError: If the network does not solve to accepted optimality or
            the reconstructed cost differs from the objective.
    """
    # --- Fixed-Design Network Dimensions ---
    # --- Integer Recovery Variables and Complete Recourse Cost ---
    model = LinearModel()
    demands = {s: pair_demands[s, c] for s, c in scenario.items()}
    allocation, spot, costs = add_network(model, instance, demands, fixed_design=facility_decision, integer=True)
    for column, coefficient in costs:
        model.objective[column] = float(coefficient)

    # --- Accepted Optimal Solution ---
    statistic = solve_model(model, stage, log_directory)

    # Exact recovery artifacts require an accepted optimal solution, not a time-limited incumbent.
    if statistic["status"] != "OPTIMAL":
        raise RuntimeError(f"Network recourse did not solve to accepted optimality: {statistic['status']}")
    # Drop numerical zeros but retain continuous values until the caller decides whether integer casting is valid.
    allocation_values = {
        key: float(model.values[variable])
        for key, variable in allocation.items()
        if float(model.values[variable]) > 1e-8
    }
    spot_values = {
        service: float(model.values[variable])
        for service, variable in spot.items()
        if float(model.values[variable]) > 1e-8
    }

    # --- Reader-Facing Cost Decomposition ---
    # Split the combined internal arc coefficient back into provisioning and distance/delay terms for the paper.
    internal_cost = sum(
        float(instance["operating_cost"][facility]) * value
        for (facility, _service), value in allocation_values.items()
    )
    distance_cost = sum(
        float(instance["distance"][facility, int(instance["service_locations"][service])])
        * float(instance["delay_cost"][service])
        * value
        for (facility, service), value in allocation_values.items()
    )
    # Spot cost remains a separate emergency-procurement component in both objective and budget accounting.
    spot_cost = sum(
        float(instance["spot_price"][service]) * value
        for service, value in spot_values.items()
    )
    # Reconstruct the complete recourse objective from saved decisions as a final value-identity check.
    total_recourse = internal_cost + distance_cost + spot_cost
    objective = float(statistic["objective_value"])
    if abs(total_recourse - objective) > 1e-6 * max(1.0, abs(objective)):
        raise RuntimeError("Network cost components do not equal the CPLEX objective.")
    # Return the sparse network decisions, cost split, and raw per-stage solver statistics together.
    return {
        "statistic": statistic,
        "allocation": allocation_values,
        "spot": spot_values,
        "internal_cost": internal_cost,
        "distance_cost": distance_cost,
        "spot_cost": spot_cost,
        "total_recourse_cost": total_recourse,
    }
