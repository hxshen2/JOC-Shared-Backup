"""Run one six-service case through all four policies, evaluation, and budget search."""
import json
import os

import pandas as pd
from . import planning
from .catalog import risk_table
from .evaluation import run_case


def run(output):
    case = "scale_0_ins_0"
    os.environ["PLANNING_SCRATCH"] = str(output / ".solver_logs")
    actual = risk_table(case)
    expected = pd.read_csv(planning.DATA / f"catalog/risk_thresholds/{case}.csv")
    pd.testing.assert_frame_equal(actual,expected,rtol=0,atol=5e-15)
    for method in planning.METHODS:
        planning.run_fixed_job(output/"planning", planning.fixed_job(case,method), "designs")
    planning.run_budget(output, smoke=True)
    run_case(output, case, smoke=True)
    cold = planning.read(output/f"planning/baseline_budget/budget/{case}/b1.00/cold.json")
    risk = cold["summary"]["objective_risk"]
    if cold["summary"]["initialization"] != "cold" or not cold["summary"]["certified"]:
        raise ValueError("Missing a certified cold-start budget result.")
    sample = pd.read_csv(output/f"evaluation_smoke/archive/{case}.csv")
    if len(sample) != 4 or not sample.panels.eq(100).all():
        raise ValueError("Missing an evaluated policy or common portfolio.")
    result = dict(case=case,policies=sample.method.tolist(),portfolios_per_policy=100,
                  baseline_budget_optimal_risk=risk,checked_threshold_rows=len(actual))
    (output/"smoke.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)

