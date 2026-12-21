"""Check portfolio evaluations, numerical figure data and the retained allocation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"


def compare(expected, actual, keys, tolerances):
    """Require identical keys and row counts; retain the first failing keys for each field."""
    left = expected.set_index(keys).sort_index()
    right = actual.set_index(keys).sort_index()
    if not left.index.is_unique or not right.index.is_unique or not left.index.equals(right.index):
        raise ValueError(f"Coverage differs: {len(left)} reference and {len(right)} result rows for {keys}.")
    failures = {}
    for col,tolerance in tolerances.items():
        if tolerance is None:
            equal = left[col].eq(right[col]).to_numpy()
        else:
            equal = np.isclose(left[col],right[col],rtol=0,atol=tolerance,equal_nan=False)
        if not np.all(equal):
            bad = ~equal
            failures[col] = dict(count=int(bad.sum()),examples=[str(k) for k in left.index[bad][:8]])
            if tolerance is not None:
                failures[col]["maximum_absolute_error"] = float((left[col]-right[col]).abs().max())
    return dict(rows=len(left),fields=len(tolerances),differences=failures)


def verify(output, part):
    checks = {}
    if part == "all":
        figures = ("budget_frontier", "network_settings", "shared_allocation",
                   "nested_sample_size")
        for name in figures:
            path = output/"paper"/(name + ".pdf")
            with path.open("rb") as stream:
                if stream.read(5) != b"%PDF-" or path.stat().st_size < 256:
                    raise ValueError(f"Missing or invalid numerical plot: {path}")
        checks["paper_figures"] = dict(rows=len(figures),differences={})
        inputs = sorted((ROOT/"data/catalog/risk_thresholds").glob("*.csv"))
        if len(inputs) != 30:
            raise ValueError("Expected the 30 baseline calibration cases.")
        count = 0
        for path in inputs:
            target = pd.read_csv(path)
            actual = pd.read_csv(output/"calibration"/path.name)
            pd.testing.assert_frame_equal(actual, target, check_exact=False, atol=5e-15, rtol=0)
            count += len(actual)
        checks["risk_thresholds"] = dict(rows=count, cases=len(inputs), differences={})
        attachment = json.loads((output/"simulation/design_attachment.json").read_bytes())
        if any(attachment.get(key) != value for key,value in {"fixed":270,"direct":24,"archived":12}.items()):
            raise ValueError("Independent physical results must be attached to the newly solved designs.")
    if part in ("panels","all"):
        actual = pd.concat([pd.read_csv(output/f"evaluation/archive/scale_{s}_ins_{i}.csv")
                            for s in range(3) for i in range(10)],ignore_index=True)
        target = pd.read_csv(REFERENCE/"portfolio_checks.csv.gz")
        cols = dict(panels=0,robust_cost=1e-6,realized_cost=1e-6,paired_design=1e-12,
            paired_realized=1e-12,mean_confidence=1e-12,minimum_confidence=1e-12,
            mean_failed=1e-12,maximum_failed=1e-12,panel_maximum_mean=1e-12,
            cost_digest=None,count_digest=None)
        checks["common_portfolios"] = compare(target,actual,["family","case_id","epsilon","n","batch","method"],cols)
        figure = "nested_sample_size"
        expected = pd.read_csv(REFERENCE/f"figures/{figure}.csv")
        new = pd.read_csv(output/f"paper/{figure}.csv")
        checks[figure] = compare(expected,new,["n","method"],dict(minimum_sla=1e-12,mean_realized=1e-6,
            paired_realized=1e-12,robust_cost=1e-6))
    if part in ("direct","all"):
        actual = pd.concat([pd.read_csv(output/f"evaluation/direct/scale_{s}_ins_0.csv") for s in range(3)])
        target = pd.read_csv(REFERENCE/"direct_portfolio_checks.csv").rename(columns={
            "mean_actual_cost":"realized_cost","paired_actual_cost_premium_vs_CVaR":"paired_realized"})
        checks["direct_portfolios"] = compare(target,actual,["n","case_id","method"],
            dict(robust_cost=1e-6,realized_cost=1e-6,paired_realized=1e-12))
    if part in ("network","all"):
        name = "allocation_edges"
        expected = pd.read_csv(REFERENCE/f"figures/{name}.csv")
        actual = pd.read_csv(output/f"paper/{name}.csv")
        checks[name] = compare(expected,actual,["setting","facility","service"],
            {k:0 for k in ["quantity","configuration","facility_x","facility_y","service_x","service_y"]})
        if part=="all" or (output/"planning/baseline_budget/budget/scale_0_ins_0/b1.00/reference.json").exists():
            def load(path):
                return json.loads((output/path).read_bytes())
            budget = load("planning/baseline_budget/budget/scale_0_ins_0/b1.00/reference.json")
            fixed = load("planning/network/network/D5.json")
            def flow(d):
                return sorted((r["i"],r["s"],r["value"]) for r in d["allocation"])
            equal = flow(budget)==flow(fixed) and all(budget[k]==fixed[k] for k in ("facilities","spot","worst_scenario"))
            checks["shared_allocation"] = dict(rows=len(flow(fixed)),differences={} if equal else {"retained_allocation":"changed"})
    if part in ("budget","all"):
        name = "budget_frontier"
        expected = pd.read_csv(REFERENCE/f"figures/{name}.csv")
        actual = pd.read_csv(output/f"paper/{name}.csv")
        checks[name] = compare(expected,actual,["case_id","beta"],dict(risk=1e-12))
    summary = dict(passed=all(not row["differences"] for row in checks.values()),checks=checks)
    folder = output/"verification"
    folder.mkdir(exist_ok=True,parents=True)
    target = folder/f"portfolio_figures_{part}.json"
    target.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(target, "PASS" if summary["passed"] else "DIFFERENCES",flush=True)
    if not summary["passed"]:
        raise ValueError(json.dumps(checks,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=["panels","direct","network","budget","all"],nargs="?",default="all")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs")
    args=parser.parse_args()
    verify(args.output.resolve(),args.part)

