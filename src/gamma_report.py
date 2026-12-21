"""Rebuild Supplement R2.8 from the full-domain CPLEX solves and six replans."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("OrderEnvelope", "Emp_CVaR", "SAA")
METHOD_LABEL = dict(zip(POLICIES, ("DRO", "CVaR", "SAA")))


def build_report(output):
    """Aggregate the fixed-facility comparisons and reproduce the replanning paragraph.

    Args:
        output: Root output directory used by the planning program.

    Returns:
        Check status and coverage. A mismatch writes the observed numbers and a
        comparison ledger before raising an error.
    """
    source = Path(output) / "planning/gamma"
    destination = Path(output) / "reports/gamma"
    destination.mkdir(parents=True, exist_ok=True)
    fixed = pd.DataFrame(
        json.loads(path.read_bytes())
        for path in sorted((source / "full_domain").glob("*.json"))
    )
    reference_dir = ROOT / "reference/gamma"
    reference = pd.read_csv(reference_dir / "fixed_design.csv").rename(
        columns={"test_gamma": "gamma"}
    )
    keys = ["case_id", "batch", "method", "service_count", "gamma"]
    if len(fixed) != 270 or fixed.duplicated(keys).any():
        raise ValueError(
            "Run planning gamma for all 270 full-domain designs before reporting."
        )
    raw = fixed.merge(
        reference,
        on=keys,
        suffixes=("", "_reference"),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if not raw._merge.eq("both").all() or not raw.gamma.eq(raw.service_count).all():
        raise ValueError(
            "The computed designs do not cover the paper's full-domain cases."
        )
    raw["cost_premium"] = raw.worst_total_cost / raw.original_robust_cost - 1
    total_vm = raw.internal_vm_count + raw.spot_vm_count
    if (total_vm <= 0).any():
        raise ValueError(
            "Expected positive total backup capacity for each cost-worst portfolio."
        )
    raw["spot_vm_fraction"] = raw.spot_vm_count / total_vm
    checked = []
    for field, atol in (
        ("original_robust_cost", 1e-6),
        ("worst_total_cost", 1e-6),
        ("internal_vm_count", 0),
        ("spot_vm_count", 0),
        ("minimum_service_sla", 1e-12),
        ("failure_fraction", 1e-12),
    ):
        check = field + "_match"
        raw[check] = np.isclose(
            raw[field], raw[field + "_reference"], rtol=0, atol=atol
        )
        checked.append(check)
    raw.to_csv(destination / "fixed_design_checks.csv", index=False)
    result = (
        raw.groupby(["service_count", "method"])
        .agg(
            designs=("case_id", "size"),
            cost_increase=("cost_premium", "mean"),
            spot_share=("spot_vm_fraction", "mean"),
            minimum_attainment=("minimum_service_sla", "min"),
            maximum_failed_share=("failure_fraction", "max"),
        )
        .reset_index()
    )
    if len(result) != 9 or not result.designs.eq(30).all():
        raise ValueError("Expected 30 training-block/instance pairs per reported row.")
    columns = [
        "cost_increase",
        "spot_share",
        "minimum_attainment",
        "maximum_failed_share",
    ]
    result[columns] *= 100
    result["method"] = result.method.map(METHOD_LABEL)
    result["method"] = pd.Categorical(
        result.method, categories=list(METHOD_LABEL.values()), ordered=True
    )
    result = result.sort_values(["service_count", "method"]).reset_index(drop=True)
    result.to_csv(destination / "fixed_facilities_full_domain.csv", index=False)
    published = pd.read_csv(reference_dir / "published_table.csv")
    np.testing.assert_array_equal(result.service_count, published.service_count)
    np.testing.assert_array_equal(result.method.astype(str), published.method)
    report_cell_matches = (
        np.abs(result[columns].to_numpy() - published[columns].to_numpy())
        <= 0.0005000001
    )

    records = []
    endpoint_reference = pd.read_csv(reference_dir / "replanned.csv")
    for entry in endpoint_reference.itertuples(index=False):
        path = (
            source
            / "replanning"
            / f"pct{entry.planning_percentage}"
            / (entry.case_id + ".json")
        )
        actual = json.loads(path.read_bytes())
        open_count = sum(actual["facilities"].values())
        spot_count = sum(actual["spot"].values())
        if (
            actual["case_id"] != entry.case_id
            or actual["method"] != "OrderEnvelope"
            or actual["batch"] != 0
            or actual["gamma"] != entry.design_gamma
        ):
            raise ValueError(f"Unexpected replanning case {path.name}.")
        valid = (
            abs(actual["robust_cost"] - entry.objective_value) <= 1e-6
            and open_count == entry.open_facilities
            and spot_count == entry.spot_vm_count
        )
        records.append(
            dict(
                case_id=entry.case_id,
                scale=int(entry.case_id.split("_")[1]),
                percentage=entry.planning_percentage,
                gamma=actual["gamma"],
                cost=actual["robust_cost"],
                open_facilities=open_count,
                spot_vms=spot_count,
                reference_cost=entry.objective_value,
                reference_open_facilities=entry.open_facilities,
                reference_spot_vms=entry.spot_vm_count,
                matches=bool(valid),
            )
        )
    endpoints = pd.DataFrame(records)
    endpoints.to_csv(destination / "replanning_endpoint_checks.csv", index=False)
    paired = (
        endpoints[endpoints.percentage.eq(20)]
        .merge(
            endpoints[endpoints.percentage.eq(100)],
            on=["case_id", "scale"],
            suffixes=("_20", "_100"),
            validate="one_to_one",
        )
        .sort_values("scale")
    )
    paired["cost_increase"] = 100 * (paired.cost_100 / paired.cost_20 - 1)
    paired.to_csv(destination / "replanning_change.csv", index=False)
    printed_endpoint_match = bool(
        np.allclose(
            paired.cost_increase, [29.487, 25.570, 25.812], rtol=0, atol=0.0005000001
        )
    )
    checks = dict(
        full_domain_designs=len(raw),
        table_rows=len(result),
        replanned_endpoints=len(endpoints),
        matching_raw_fields=int(raw[checked].to_numpy().sum()),
        raw_fields=len(raw) * len(checked),
        matching_printed_cells=int(report_cell_matches.sum()),
        printed_cells=report_cell_matches.size,
        matching_endpoints=int(endpoints.matches.sum()),
        printed_cost_changes_match=printed_endpoint_match,
    )
    checks["passed"] = bool(
        raw[checked].all().all()
        and report_cell_matches.all()
        and endpoints.matches.all()
        and printed_endpoint_match
    )
    (destination / "verification.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8"
    )
    if not checks["passed"]:
        raise ValueError(f"Gamma differences recorded in {destination}")
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    print(build_report(parser.parse_args().output))
