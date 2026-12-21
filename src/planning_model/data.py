"""Read external frozen instances and run-local finite risk tables.

Instance arrays are aligned to explicit zero-based IDs. Complete arc costs
include provisioning and distance-weighted delay; the eligible-arc rule is
distance >= D. Sensitivities clone in-memory data and retain the baseline spot
prices. No function in this module writes to the source instance directory.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd


def load_instance(case_directory: Path) -> dict[str, object]:
    """Load one frozen R1 instance from its human-readable CSV files.

    The loader validates the file inventory and scalar parameters, aligns all
    facility and service arrays by explicit zero-based IDs, and reconstructs
    the distance-eligible arcs with complete internal unit costs. It then reads
    the configuration ranks, names, and heavy groups and returns one plain
    dictionary ready for every solver and evidence routine.

    Args:
        case_directory: Directory containing the frozen instance CSV files.

    Returns:
        dict[str, object]: Model coordinates case_id/variant (str), scale and
        instance (int); facility_count, service_count, minimum_open_facilities,
        gamma, out_of_sample_replications (int); minimum_distance (grid units),
        epsilon0, availability_level, cvar_upper_tail_fraction (probabilities),
        time_horizon/time_step (time units); and ID-aligned NumPy arrays:
        fixed_cost (cost/facility), operating_cost (cost/VM), delay_cost
        (cost/VM/distance), capacity (integer VMs), service_locations (integer
        location IDs), spot_price (cost/VM), distance (facility-by-location grid
        distance). Domain maps are configuration_sets (service -> ordered IDs),
        heavy_configurations (service -> frozenset IDs), configuration_names
        ((service, configuration) -> archive name), eligible_facilities
        (service -> ordered facility IDs), and internal_unit_cost
        ((facility, service) -> complete cost/VM).

    Raises:
        FileNotFoundError: If a required CSV file is absent.
        ValueError: If identifiers are not consecutive or an eligible supplier
            set is empty.
    """
    # --- Required CSV Inventory ---
    # Keep the file contract explicit because no JSON manifest mediates the compact package.
    required_files = (
        "Capacity.csv",
        "ConfigurationSets.csv",
        "DelayCost.csv",
        "FixedCost.csv",
        "KeyParameters.csv",
        "OperationalCost.csv",
        "ServiceLocation.csv",
        "SpotPrice.csv",
    )

    # Report the first missing primitive with its resolved case-local path.
    for name in required_files:
        if not (case_directory / name).is_file():
            raise FileNotFoundError(f"Missing frozen instance file: {case_directory / name}")

    # --- Scalar Parameters ---
    # KeyParameters is converted to a name/value mapping only after its exact three-column schema is checked.
    parameter_frame = pd.read_csv(case_directory / "KeyParameters.csv", encoding="utf-8")
    if list(parameter_frame.columns) != ["parameter", "value", "description"]:
        raise ValueError("KeyParameters.csv has an unexpected schema.")
    if parameter_frame["parameter"].duplicated().any():
        raise ValueError("KeyParameters.csv contains duplicate parameter names.")

    # strict=True guarantees that parameter names and values cannot be silently truncated during pairing.
    parameters = dict(zip(parameter_frame["parameter"], parameter_frame["value"], strict=True))

    # These scalars are the minimum set required to reconstruct model and evaluation semantics.
    required_parameters = {
        "scale",
        "instance",
        "variant",
        "numLocation",
        "numService",
        "N",
        "D",
        "T",
        "delta_t",
        "alpha",
        "epsilon0",
        "Gamma",
        "outOfSampleReplications",
        "cvarUpperTailFraction",
    }
    missing_parameters = required_parameters - set(parameters)
    if missing_parameters:
        raise ValueError(f"KeyParameters.csv omits parameters: {sorted(missing_parameters)}")
    # Counts determine all subsequent expected identifier domains and matrix dimensions.
    facility_count = int(parameters["numLocation"])
    service_count = int(parameters["numService"])

    # --- Consecutive Facility and Service Arrays ---
    # Sort by explicit IDs before converting columns to NumPy so array position equals model identifier.
    fixed_frame = pd.read_csv(case_directory / "FixedCost.csv", encoding="utf-8").sort_values("facility_id")
    operating_frame = pd.read_csv(case_directory / "OperationalCost.csv", encoding="utf-8").sort_values("facility_id")
    capacity_frame = pd.read_csv(case_directory / "Capacity.csv", encoding="utf-8").sort_values("facility_id")
    delay_frame = pd.read_csv(case_directory / "DelayCost.csv", encoding="utf-8").sort_values("service_id")
    location_frame = pd.read_csv(case_directory / "ServiceLocation.csv", encoding="utf-8").sort_values("service_id")
    spot_frame = pd.read_csv(case_directory / "SpotPrice.csv", encoding="utf-8").sort_values("service_id")
    # Expected zero-based domains prevent missing, duplicate, or one-based IDs from shifting model data.
    expected_facilities = list(range(facility_count))
    expected_services = list(range(service_count))
    for name, frame, column, expected in (
        ("FixedCost.csv", fixed_frame, "facility_id", expected_facilities),
        ("OperationalCost.csv", operating_frame, "facility_id", expected_facilities),
        ("Capacity.csv", capacity_frame, "facility_id", expected_facilities),
        ("DelayCost.csv", delay_frame, "service_id", expected_services),
        ("ServiceLocation.csv", location_frame, "service_id", expected_services),
        ("SpotPrice.csv", spot_frame, "service_id", expected_services),
    ):
        # Validate integrality before casting; values such as 1.5 must never be silently truncated.
        identifiers = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not np.equal(identifiers, np.round(identifiers)).all():
            raise ValueError(f"{name} identifiers must be integer-valued.")
        if identifiers.astype(int).tolist() != expected:
            raise ValueError(f"{name} must contain consecutive identifiers.")

    # --- Distance Matrix and Complete Arc Costs ---
    # Distance rows are aligned by facility_id and columns retain the location order written by prepare.py.
    distance_frame = pd.read_csv(case_directory.parent / "Distance.csv", encoding="utf-8").sort_values("facility_id")
    distance = distance_frame.drop(columns="facility_id").to_numpy(dtype=float)
    if distance.shape != (facility_count, facility_count):
        raise ValueError(f"Distance.csv has shape {distance.shape}, expected {(facility_count, facility_count)}.")
    # Service locations must be integral because they select columns from the square distance matrix.
    raw_locations = pd.to_numeric(location_frame["location_id"], errors="raise").to_numpy(dtype=float)
    if not np.equal(raw_locations, np.round(raw_locations)).all():
        raise ValueError("ServiceLocation.csv locations must be integer-valued.")
    service_locations = raw_locations.astype(int)
    # Convert each primitive to a dense ID-aligned array used directly by CPLEX model construction.
    operating_cost = operating_frame["internal_vm_unit_cost"].to_numpy(dtype=float)
    delay_cost = delay_frame["delay_cost_per_distance_unit"].to_numpy(dtype=float)
    fixed_cost = fixed_frame["fixed_facility_cost"].to_numpy(dtype=float)
    raw_capacity = pd.to_numeric(capacity_frame["capacity_vm"], errors="raise").to_numpy(dtype=float)
    spot_price = spot_frame["spot_unit_price"].to_numpy(dtype=float)
    # Capacity is the only integer primitive; all cost and distance arrays may remain continuous.
    if not np.equal(raw_capacity, np.round(raw_capacity)).all() or (raw_capacity < 0.0).any():
        raise ValueError("Capacity.csv capacities must be nonnegative integers.")
    # Reject invalid numeric values as a single primitive-data boundary check before deriving model costs.
    if any(
        not np.isfinite(values).all() or (values < 0.0).any()
        for values in (fixed_cost, operating_cost, delay_cost, raw_capacity, spot_price, distance)
    ):
        raise ValueError("Instance costs, capacities, and distances must be finite and nonnegative.")
    if (service_locations < 0).any() or (service_locations >= facility_count).any():
        raise ValueError("ServiceLocation.csv contains an out-of-range location.")
    # --- Eligible Arc Reconstruction ---
    minimum_distance = float(parameters["D"])
    eligible_facilities: dict[int, tuple[int, ...]] = {}
    internal_unit_cost: dict[tuple[int, int], float] = {}
    for service in expected_services:
        location = int(service_locations[service])

        # The model admits an internal arc exactly when its frozen distance meets the threshold from below.
        eligible = tuple(
            facility
            for facility in expected_facilities
            if float(distance[facility, location]) >= minimum_distance
        )
        if not eligible:
            raise ValueError(f"Service {service} has no eligible internal supplier.")
        eligible_facilities[service] = eligible
        for facility in eligible:
            # Complete per-VM arc cost restores both provisioning and distance/delay-weighted components.
            internal_unit_cost[facility, service] = float(
                operating_cost[facility] + distance[facility, location] * delay_cost[service]
            )

    # --- Configuration Sets and Heavy-Group Membership ---
    # Configuration rows are interpreted within service so equal catalog IDs may legitimately recur across services.
    configuration_frame = pd.read_csv(case_directory / "ConfigurationSets.csv", encoding="utf-8")
    configuration_sets: dict[int, tuple[int, ...]] = {}
    heavy_configurations: dict[int, frozenset[int]] = {}
    configuration_names: dict[tuple[int, int], str] = {}
    for service in expected_services:
        # Rank sorting restores the exact order used to define the final two heavy configurations.
        service_rows = configuration_frame.loc[
            configuration_frame["service_id"] == service
        ].sort_values("configuration_rank")
        configurations = tuple(service_rows["catalog_index"].astype(int))
        if not configurations:
            raise ValueError(f"Service {service} has no configurations.")
        # Consecutive ranks make the heavy-group rule independent of incidental CSV row order.
        expected_ranks = list(range(len(service_rows)))
        if service_rows["configuration_rank"].astype(int).tolist() != expected_ranks:
            raise ValueError(f"Service {service} configuration ranks are not consecutive.")
        if len(set(configurations)) != len(configurations):
            raise ValueError(f"Service {service} contains duplicate configurations.")
        # Binary flags must match the R1 convention rather than merely containing two arbitrary heavy rows.
        heavy_flags = service_rows["is_heavy"].astype(int).tolist()
        if any(value not in {0, 1} for value in heavy_flags):
            raise ValueError(f"Service {service} has a nonbinary heavy flag.")
        if heavy_flags != [0] * max(0, len(heavy_flags) - 2) + [1] * min(2, len(heavy_flags)):
            raise ValueError(f"Service {service} heavy configurations are not the final two R1 ranks.")
        # Store tuple/frozenset domains to prevent accidental mutation during repeated solver calls.
        configuration_sets[service] = configurations
        heavy_configurations[service] = frozenset(
            service_rows.loc[service_rows["is_heavy"] == 1, "catalog_index"].astype(int)
        )
        # Pair-level names locate the archived BS-SPR samples used by benchmarks and out-of-sample evaluation.
        for row in service_rows.itertuples(index=False):
            configuration_names[service, int(row.catalog_index)] = str(row.configuration_name)

    # --- Plain Dictionary Contract ---
    # Return independent primitives and derived domains without introducing a configuration class layer.
    return {
        "case_id": case_directory.name,
        "scale": int(parameters["scale"]),
        "instance": int(parameters["instance"]),
        "variant": str(parameters["variant"]),
        "facility_count": facility_count,
        "service_count": service_count,
        "minimum_open_facilities": int(parameters["N"]),
        "minimum_distance": minimum_distance,
        "gamma": int(parameters["Gamma"]),
        "epsilon0": float(parameters["epsilon0"]),
        "time_horizon": float(parameters["T"]),
        "time_step": float(parameters["delta_t"]),
        "availability_level": float(parameters["alpha"]),
        "out_of_sample_replications": int(parameters["outOfSampleReplications"]),
        "cvar_upper_tail_fraction": float(parameters["cvarUpperTailFraction"]),
        "fixed_cost": fixed_cost,
        "operating_cost": operating_cost,
        "delay_cost": delay_cost,
        "capacity": raw_capacity.astype(int),
        "service_locations": service_locations,
        "spot_price": spot_price,
        "distance": distance,
        "configuration_sets": configuration_sets,
        "heavy_configurations": heavy_configurations,
        "configuration_names": configuration_names,
        "eligible_facilities": eligible_facilities,
        "internal_unit_cost": internal_unit_cost,
    }


def load_risk_table(risk_csv: Path | pd.DataFrame) -> dict[str, object]:
    """Load one finite configuration-level risk table from CSV.

    The function validates the row grain, numeric domains, endpoint flags, and
    contiguous backup levels. It materializes direct lookup dictionaries for
    risk values, level domains, and VM demands, then builds the sorted finite
    breakpoint set used by both optimization models.

    Args:
        risk_csv: CSV with service, configuration, backup level, and required
            risk columns.

    Returns:
        dict[str, object]: values maps (service, configuration, backup_level) to
        required-risk probabilities; levels maps each pair to ordered integer
        backup levels; level_demands maps (service, level) to integer VMs;
        breakpoints is the sorted probability tuple including zero and one.
        records is the validated DataFrame with service_id, configuration_id
        (int), configuration_name (str), backup_level (int, VMs),
        training_sample_count (int), theta (float, time units), target (float,
        sample-count times time), required_risk (float probability),
        endpoint_attainable and closed_end_capped (bool). Any additional source
        columns remain unchanged and are not used by the solver.

    Raises:
        FileNotFoundError: If the risk CSV does not exist.
        ValueError: If identifiers are duplicated or risk values fall outside
            the closed interval from zero to one.
    """
    # --- Source Boundary ---
    # --- Typed Risk Records ---
    # The composite key fixes the row grain at service/configuration/backup-level.
    frame = risk_csv.copy() if isinstance(risk_csv, pd.DataFrame) else pd.read_csv(risk_csv, encoding="utf-8")
    key_columns = ["service_id", "configuration_id", "backup_level"]
    required_columns = {
        *key_columns,
        "configuration_name",
        "training_sample_count",
        "theta",
        "target",
        "required_risk",
        "endpoint_attainable",
        "closed_end_capped",
    }
    # Additional columns are tolerated, but every solver and audit field must be present.
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"Risk table is missing columns: {sorted(missing)}")
    for column in (*key_columns, "training_sample_count"):
        # Validate integrality in floating representation before assigning stable integer dtypes.
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.round(values)).all():
            raise ValueError(f"Risk-table column {column} must contain finite integers.")
        frame[column] = values.astype(int)
    if (frame[[*key_columns, "training_sample_count"]] < 0).any().any():
        raise ValueError("Risk-table identifiers, levels, and sample counts cannot be negative.")
    if frame.duplicated(key_columns).any():
        raise ValueError("Risk table contains duplicate service/configuration/backup keys.")
    # Required risk is a closed probability; both endpoints are valid finite breakpoints.
    risks = frame["required_risk"].to_numpy(dtype=float)
    if not np.isfinite(risks).all() or ((risks < 0.0) | (risks > 1.0)).any():
        raise ValueError("Every required_risk value must be finite and lie in [0, 1].")
    for column in ("theta", "target"):
        # Radius-related fields are retained for evidence and must stay in their nonnegative mathematical domain.
        numeric = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or (numeric < 0.0).any():
            raise ValueError(f"Risk-table column {column} must be finite and nonnegative.")
    for column in ("endpoint_attainable", "closed_end_capped"):
        if frame[column].dtype != bool:
            # Normalize only unambiguous textual booleans; numeric truthiness would hide malformed CSV data.
            normalized = frame[column].astype(str).str.strip().str.lower()
            if not normalized.isin({"true", "false"}).all():
                raise ValueError(f"Risk-table column {column} must contain booleans.")
            frame[column] = normalized.eq("true")
    # A capped closed end occurs exactly at risk one when the finite prefix cannot attain the target.
    expected_capped = (frame["required_risk"] == 1.0) & (~frame["endpoint_attainable"])
    if not expected_capped.equals(frame["closed_end_capped"]):
        raise ValueError("closed_end_capped does not match the endpoint risk convention.")

    # --- Fast Pair-Level Domains ---
    # Materialize direct dictionaries once so threshold tests avoid repeated DataFrame filtering.
    values: dict[tuple[int, int, int], float] = {}
    levels: dict[tuple[int, int], tuple[int, ...]] = {}
    # Preserve the risk value at every explicit service/configuration/level key.
    for row in frame.itertuples(index=False):
        values[int(row.service_id), int(row.configuration_id), int(row.backup_level)] = float(
            row.required_risk
        )
    for (service, configuration), rows in frame.groupby(
        ["service_id", "configuration_id"], sort=True
    ):
        # Each pair must expose the complete finite level sequence from one through its catalog maximum.
        pair_levels = tuple(sorted(rows["backup_level"].astype(int).tolist()))
        if pair_levels != tuple(range(1, max(pair_levels) + 1)):
            raise ValueError(
                f"Risk levels for {(int(service), int(configuration))} must be contiguous from one."
            )
        levels[int(service), int(configuration)] = pair_levels
    # In this model a selected backup level equals its service-level VM demand.
    level_demands = {
        (int(service), int(level)): int(level)
        for service, level in frame[["service_id", "backup_level"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    }
    # Include both closed endpoints even when no empirical record happens to attain them.
    breakpoints = tuple(sorted({0.0, 1.0, *values.values()}))

    # Return both optimized lookup domains and the typed records needed for readable evidence.
    return {
        "values": values,
        "levels": levels,
        "level_demands": level_demands,
        "breakpoints": breakpoints,
        "records": frame,
    }


def make_sensitivity_variant(
    instance: dict[str, object],
    *,
    minimum_distance: float | None = None,
    colocate_services: tuple[int, int] | None = None,
) -> dict[str, object]:
    """Clone one instance while changing only the requested sensitivity input.

    The baseline dictionary is deep-copied before changing the distance
    threshold or moving one service to an anchor location. Eligible arcs and
    complete internal unit costs are then rebuilt, while all primitive costs,
    capacities, configurations, distances, and spot prices remain frozen.

    Args:
        instance: Baseline plain instance dictionary returned by
            :func:`load_instance`.
        minimum_distance: Replacement admissible-arc threshold, when provided.
        colocate_services: Zero-based ``(anchor, moved)`` service identifiers.

    Returns:
        dict[str, object]: Independent variant with recomputed eligible arcs and
        complete internal unit costs. Spot prices remain frozen.

    Raises:
        ValueError: If a changed threshold leaves any service without an
            eligible internal supplier.
    """
    # Deep-copy nested dictionaries so sensitivity runs cannot mutate the frozen baseline in memory.
    variant = deepcopy(instance)

    # --- Requested Structural Change ---
    if minimum_distance is not None:
        # Distance sensitivity changes only the admissible-arc threshold and its descriptive variant label.
        variant["minimum_distance"] = float(minimum_distance)
        variant["variant"] = f"minimum_distance_{float(minimum_distance):g}"
    if colocate_services is not None:
        anchor, moved = colocate_services

        # Copy the location array before moving the requested service to the anchor's location.
        locations = np.asarray(variant["service_locations"], dtype=int).copy()
        locations[moved] = locations[anchor]
        variant["service_locations"] = locations
        variant["variant"] = f"colocate_services_{anchor + 1}_{moved + 1}"

    # --- Recomputed Arcs with Frozen Primitive Costs and Spot Prices ---
    # Primitive cost, capacity, distance, configuration, and spot-price inputs remain unchanged.
    facility_count = int(variant["facility_count"])
    service_count = int(variant["service_count"])
    distance = np.asarray(variant["distance"], dtype=float)
    locations = np.asarray(variant["service_locations"], dtype=int)
    operating = np.asarray(variant["operating_cost"], dtype=float)
    delay = np.asarray(variant["delay_cost"], dtype=float)
    threshold = float(variant["minimum_distance"])
    eligible_facilities: dict[int, tuple[int, ...]] = {}
    internal_unit_cost: dict[tuple[int, int], float] = {}
    for service in range(service_count):
        location = int(locations[service])

        # Recompute eligibility from the requested location/threshold while retaining the original distance matrix.
        eligible = tuple(
            facility
            for facility in range(facility_count)
            if float(distance[facility, location]) >= threshold
        )
        if not eligible:
            raise ValueError(f"Sensitivity variant leaves service {service} without an eligible supplier.")
        eligible_facilities[service] = eligible
        for facility in eligible:
            # Recalculate only the derived arc cost because co-location may change the service's distance column.
            internal_unit_cost[facility, service] = float(
                operating[facility] + distance[facility, location] * delay[service]
            )
    # Replace only the two derived arc dictionaries; frozen spot prices intentionally do not follow D or location.
    variant["eligible_facilities"] = eligible_facilities
    variant["internal_unit_cost"] = internal_unit_cost
    return variant
