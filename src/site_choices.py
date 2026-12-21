"""Reproduce Figure 5, the two R2.8 comparisons and the R2.4 catalog floors."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
FIGURE = "site_choices_decomposed"
REPLANS = "replanning_20_to_full"
FLOORS = "risk_floors"
PDF_SHA256 = "040d050e4312d255cf8f6e862fafc17c1416edde517b7db3ce3a95eb8a01e8ab"


def _rows(path):
    """Read one CSV with its original column names.

    Args:
        path: Input CSV path.

    Returns:
        A list of string dictionaries in file order.
    """
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _floor(case, thresholds, budget):
    """Find one binding configuration and compare the floor with the funded risk.

    Args:
        case: Instance identifier.
        thresholds: Directory of risk thresholds at the baseline radii.
        budget: Budget solution summary at beta 1.20.

    Returns:
        A case record with one maximizing triple and both risks as probabilities.

    Raises:
        ValueError: A catalog ceiling is missing, duplicated or inconsistent,
            or the reported risk falls below the floor.
    """
    # Identify each ceiling from the instance domain, independently of CSV order.
    domain = _rows(ROOT / "data/instances" / case / "ConfigurationSets.csv")
    ceilings = {(int(r["service_id"]), int(r["catalog_index"]), int(r["max_vm_level"])) for r in domain}
    risks = {}
    for row in _rows(thresholds / f"{case}.csv"):
        key = tuple(int(row[k]) for k in ("service_id", "configuration_id", "backup_level"))
        if key in ceilings:
            risk = float(row["raw_required_risk"])
            if (key in risks or not 0 <= risk <= 1 or
                    not math.isclose(risk, float(row["required_risk"]), abs_tol=1e-12, rel_tol=0)):
                raise ValueError(f"Inconsistent ceiling in {case} at {key}")
            risks[key] = risk
    if risks.keys() != ceilings or len(ceilings) != len(domain):
        raise ValueError(f"Catalog coverage differs in {case}")

    # Descending qualification requires the highest level to pass for every pair.
    binding = max(sorted(risks), key=risks.get)
    floor = risks[binding]
    funded = budget["objective_risk"]
    if not floor - 1e-12 <= funded <= 1 or budget["lower_bound_index"] != budget["upper_bound_index"]:
        raise ValueError(f"Invalid budget risk or certificate in {case}")
    return dict(case_id=case, configurations=len(risks), service_id=binding[0],
                configuration_id=binding[1], backup_level=binding[2], risk_floor=floor,
                risk_beta_1_20=funded, reaches_floor=abs(funded - floor) <= 1e-12)


def _tables(output=None):
    """Extract the two comparisons and all 30 floors from a single source.

    Args:
        output: Root of a full run. None selects the packaged archive.

    Returns:
        A mapping of table names to lists of case dictionaries.

    Raises:
        ValueError: A plan has the wrong identity, domain, cost or requirements.
    """
    if output is None:
        with gzip.open(ROOT / "reference/planning/solutions.json.gz", "rt", encoding="utf-8") as stream:
            solutions = json.load(stream)
        fixed = _rows(ROOT / "reference/gamma/fixed_design.csv")
        endpoints = _rows(ROOT / "reference/gamma/replanned.csv")
        thresholds = ROOT / "data/catalog/risk_thresholds"
    else:
        planning = output / "planning"
        thresholds = output / "calibration"

    sites, replans, floors = [], [], []
    for scale, size in enumerate((6, 15, 30)):
        for instance in range(10):
            case = f"scale_{scale}_ins_{instance}"
            # The seven-budget series supplies the endpoint outside the timing grid.
            job = f"budget/{case}/b1.20/reference"
            path = f"baseline_budget/{job}.json"
            if output is None:
                result = solutions[path]
            else:
                result = json.loads((planning / path).read_bytes())
                if (result["job"]["id"] != job or result["job"]["case_id"] != case
                        or result["job"]["beta"] != 1.2 or result["case_id"] != case):
                    raise ValueError(f"Unexpected budget record for {case}")
            floors.append(_floor(case, thresholds, result["summary"]))

        # The site comparisons use only instance zero and training block zero.
        case = f"scale_{scale}_ins_0"
        name = f"OrderEnvelope_n3000_b0_eps005_{case}.json"
        params = {r["parameter"]: r["value"] for r in _rows(ROOT / "data/instances" / case / "KeyParameters.csv")}
        if int(params["Gamma"]) != size * 40 // 100 or int(params["numService"]) != size:
            raise ValueError(f"Unexpected baseline domain for {case}")
        if output is None:
            baseline, = (r for r in fixed if r["case_id"] == case and r["batch"] == "0"
                         and r["method"] == "OrderEnvelope")
            test_gamma = int(baseline["test_gamma"])
        else:
            baseline = json.loads((planning / "gamma/full_domain" / name).read_bytes())
            if (baseline["case_id"], baseline["batch"], baseline["method"]) != (case, 0, "OrderEnvelope"):
                raise ValueError(f"Unmatched fixed sites in {case}")
            test_gamma = baseline["gamma"]

        requirements = []
        plans = {}
        for pct in (40, 20, 100):
            rel = f"designs/{name}" if pct == 40 else f"gamma/replanning/pct{pct}/{case}.json"
            gamma = size * pct // 100
            if output is None:
                plan = solutions[rel]
                requirements.append(plan["decisions"]["requirements"])
                if pct != 40:
                    row, = (r for r in endpoints if r["case_id"] == case and int(r["planning_percentage"]) == pct)
                    if (int(row["design_gamma"]) != gamma or
                            abs(float(row["objective_value"]) - plan["summary"]["objective_value"]) > 1e-6):
                        raise ValueError(f"Unexpected archived replan in {case}")
                    plans[pct] = (float(row["objective_value"]), int(row["open_facilities"]), int(row["spot_vm_count"]))
            else:
                plan = json.loads((planning / rel).read_bytes())
                if (plan["case_id"], plan["method"], plan["batch"], plan["n"], plan["epsilon"], plan["gamma"]) != (
                        case, "OrderEnvelope", 0, 3000, 0.05, gamma):
                    raise ValueError(f"Unexpected planning record in {rel}")
                requirements.append(sorted((r["s"], r["c"], r["level"], r["demand"], r["catalog_row"])
                                           for r in plan["pair_rules"]))
                plans[pct] = (plan["robust_cost"], sum(plan["facilities"].values()), sum(plan["spot"].values()))
            if pct == 40:
                baseline_fixed = plan["summary"]["fixed_facility_cost"]
                original = plan["summary"]["objective_value"]
            elif pct == 100:
                full_fixed = plan["summary"]["fixed_facility_cost"]
        if (test_gamma != size or int(baseline["service_count"]) != size or
                abs(float(baseline["original_robust_cost"]) - original) > 1e-6 or
                not requirements[0] or not requirements[0] == requirements[1] == requirements[2]):
            raise ValueError(f"Unmatched DRO plans for {case}")

        # Figure 5 evaluates both layouts on the full domain.
        baseline_total = float(baseline["worst_total_cost"])
        full_total, full_open, full_spot = plans[100]
        sites.append(dict(case_id=case, services=size, baseline_gamma=size * 40 // 100, evaluation_gamma=size,
                          baseline_cost=baseline_total, full_cost=full_total, baseline_fixed=baseline_fixed,
                          full_fixed=full_fixed, baseline_operating=baseline_total - baseline_fixed,
                          full_operating=full_total - full_fixed, baseline_spot=int(baseline["spot_vm_count"]),
                          full_spot=full_spot, savings_pct=100 * (1 - full_total / baseline_total)))

        # The other R2.8 comparison evaluates each plan on its own design domain.
        small_total, small_open, small_spot = plans[20]
        replans.append(dict(case_id=case, services=size, gamma_20=size // 5, gamma_full=size,
                            cost_20=small_total, cost_full=full_total, open_20=small_open, open_full=full_open,
                            spot_20=small_spot, spot_full=full_spot, increase_pct=100 * (full_total / small_total - 1)))
    return {FIGURE: sites, REPLANS: replans, FLOORS: floors}


def _draw(rows):
    """Draw both panels using the manuscript's original vector layout.

    Args:
        rows: Figure 5 plan pairs ordered by service count.

    Returns:
        PDF bytes with deterministic metadata.
    """
    destination = io.BytesIO()
    canvas = Canvas(destination, pagesize=(470, 104), invariant=1)
    blue = '#204D70'
    pale = '#BCD2E2'
    ink = '#151d24'

    def text(x, y, t, size=9, align='c', bold=False, color=ink):
        """Place a label relative to its anchor in PDF points.

        Args:
            x: Horizontal anchor.
            y: Text baseline.
            t: Label value.
            size: Font size in points.
            align: One of c, l or r for center, left or right alignment.
            bold: Use the bold typeface.
            color: Hexadecimal text color.
        """
        canvas.setFont('Times-Bold' if bold else 'Times-Roman', size)
        canvas.setFillColor(HexColor(color))
        {'c': canvas.drawCentredString, 'l': canvas.drawString, 'r': canvas.drawRightString}[align](x, y, str(t))

    def rect(x, y, w, h, color):
        """Paint a bar or axis in PDF points.

        Args:
            x: Left edge.
            y: Lower edge.
            w: Width.
            h: Height.
            color: Hexadecimal fill color.
        """
        canvas.setFillColor(HexColor(color))
        canvas.rect(x, y, w, h, stroke=0, fill=1)
    text(160, 94, '(a) Worst-case total cost (thousands)', 10, bold=True)
    text(378, 94, '(b) Spot purchases (VMs)', 10, bold=True)
    for x, color, description in [(64, blue, 'Fixed investment'), (151, pale, 'Worst-case operating cost')]:
        rect(x, 82, 10, 6.5, color)
        text(x + 14, 82, description, 8.6, 'l')
    text(378, 82, 'In the reported cost-maximizing portfolio', 8.6)
    for index, row in enumerate(rows):
        n = row["services"]
        baseline_cost, full_cost = row["baseline_cost"], row["full_cost"]
        baseline_fixed, full_fixed = row["baseline_fixed"], row["full_fixed"]
        base_spot, full_spot = row["baseline_spot"], row["full_spot"]
        y = 70 - 20 * index
        text(16, y - 7, str(n), 9.4, 'c', True)
        for plan, (t, f, s) in enumerate([(baseline_cost, baseline_fixed, base_spot), (full_cost, full_fixed, full_spot)]):
            row_y = y - plan * 9
            for label_x in (63, 315):
                text(label_x, row_y - 3, ['Baseline', 'Full set'][plan], 8.6, 'r')
            rect(69, row_y - 3.2, 0.975 * f / 1000, 6.4, blue)
            rect(69 + 0.975 * f / 1000, row_y - 3.2, 0.975 * (t - f) / 1000, 6.4, pale)
            text(73 + 0.975 * t / 1000, row_y - 3, f'{t / 1000:.1f}', 8.6, 'l')
            rect(321, row_y - 3.2, s * 0.88, 6.4, blue)
            text(325 + s * 0.88, row_y - 3, s, 8.6, 'l')
    for left, scale, ticks in [(69, 0.975, range(0, 201, 50)), (321, 0.88, range(0, 151, 30))]:
        rect(left, 14, scale * max(ticks), 0.5, '#6B7881')
        rect(left, 14, 0.45, 61, '#6B7881')
        for t in ticks:
            rect(left + t * scale, 11.5, 0.45, 3, '#6B7881')
            text(left + t * scale, 2, t, 8.4)
    text(16, 82, 'Services', 8.6)
    canvas.save()
    return destination.getvalue()


def generate(output, *, archive=False):
    """Write Figure 5 and three numeric tables under the paper directory.

    Args:
        output: Root results directory.
        archive: Use only packaged records for an archive replay.

    Raises:
        ValueError: An input comparison is inconsistent or archive replay
            would overwrite a registered run.
    """
    output = Path(output)
    if archive and ((output / "run.json").exists() or (output / "planning").exists()):
        raise ValueError("Choose a separate output directory for archive replay.")
    tables = _tables(None if archive else output)
    folder = output / "paper"
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (folder / f"{FIGURE}.pdf").write_bytes(_draw(tables[FIGURE]))


def verify(output, *, archive=False):
    """Check saved tables, figure and printed results against their inputs.

    Args:
        output: Root directory containing the paper outputs.
        archive: Check a replay made without local calibration or planning.

    Returns:
        The summary also written to verification/site_choices.json.

    Raises:
        ValueError: Source records, saved outputs or manuscript values disagree.
    """
    output = Path(output)
    folder = output / "paper"
    expected = _tables()
    actual = expected if archive else _tables(output)
    for name, rows in actual.items():
        saved = _rows(folder / f"{name}.csv")
        for row, ref, result in zip(rows, expected[name], saved, strict=True):
            if result != {k: str(v) for k, v in row.items()}:
                raise ValueError(f"Saved {name} data differ from inputs for {row['case_id']}")
            for key, value in ref.items():
                # Costs and percentages tolerate solver noise. Counts and labels are exact.
                if isinstance(value, float):
                    tol = 1e-12 if name == FLOORS else 1e-6
                    matches = math.isclose(row[key], value, abs_tol=tol, rel_tol=0)
                else:
                    matches = row[key] == value
                if not matches:
                    raise ValueError(f"Archive mismatch in {name} for {row['case_id']} field {key}")

    # R2.8 gives separate denominators, costs and counts for the two comparisons.
    savings = [(41672.69, 24286.77, 41.72, 31), (94193.53, 56108.58, 40.43, 74),
               (189214.34, 117997.45, 37.64, 140)]
    increases = [(29.487, 5, 6), (25.570, 12, 15), (25.812, 23, 29)]
    for row, target in zip(actual[FIGURE], savings, strict=True):
        observed = (round(row["baseline_cost"], 2), round(row["full_cost"], 2),
                    round(row["savings_pct"], 2), row["baseline_spot"])
        if (observed != target or row["full_spot"] or row["baseline_fixed"] >= row["full_fixed"]
                or row["baseline_operating"] <= row["full_operating"]):
            raise ValueError(f"R2.8 full-domain comparison differs for {row['case_id']}")
    for row, target in zip(actual[REPLANS], increases, strict=True):
        observed = (round(row["increase_pct"], 3), row["open_20"], row["open_full"])
        if observed != target or row["spot_20"] or row["spot_full"]:
            raise ValueError(f"R2.8 replanning comparison differs for {row['case_id']}")

    # R2.4 reports the range in percent and identifies the sole binding instance.
    risks = [100 * row["risk_floor"] for row in actual[FLOORS]]
    limits = [round(min(risks), 4), round(max(risks), 4)]
    reached = [row["case_id"] for row in actual[FLOORS] if row["reaches_floor"]]
    if len(risks) != 30 or limits != [1.0531, 1.0864] or reached != ["scale_0_ins_0"]:
        raise ValueError("R2.4 risk floors differ from the published results.")

    pdf = (folder / f"{FIGURE}.pdf").read_bytes()
    if pdf != _draw(actual[FIGURE]):
        raise ValueError("Figure 5 differs from the plan pairs.")
    digest = hashlib.sha256(pdf).hexdigest()
    report = dict(passed=True, source="archive" if archive else "generated",
                  site_pairs=len(actual[FIGURE]), replanning_pairs=len(actual[REPLANS]),
                  floor_cases=len(risks), floor_range_pct=limits, at_floor_beta_1_20=reached,
                  figure_sha256=digest, identical_to_manuscript_pdf=digest == PDF_SHA256)
    target = output / "verification/site_choices.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "verify", "archive"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    replay = args.mode == "archive"
    root = args.output or ROOT / ("outputs-archive" if replay else "outputs")
    if args.mode != "verify":
        generate(root, archive=replay)
    if args.mode != "generate":
        print(json.dumps(verify(root, archive=replay), indent=2))
