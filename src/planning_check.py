"""Check fresh CPLEX designs and budgets against the paper's independent reference records."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

if __package__:
    from . import planning as plan
else:
    import planning as plan


def digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def decisions(record):
    """Canonical hashes allow equivalent physical decisions to be recognized across systems."""
    return dict(
        sites=digest(sorted(int(i) for i, v in record['facilities'].items() if v)),
        portfolio=digest(sorted((int(s), int(c)) for s, c in record['worst_scenario'].items())),
        allocations=digest(sorted((r['i'],r['s'],int(r['value'])) for r in record['allocation'] if r['value'])),
        spot=digest(sorted((int(s),round(v)) for s,v in record['spot'].items() if round(v))),
        requirements=digest(sorted((r['s'],r['c'],r['level'],r['demand'],r['catalog_row']) for r in record['pair_rules'])))


def primal(record):
    """Verify integer flow, admissible links, capacities and the objective independently."""
    case = plan.load_case(record['case_id'])
    variant = record['summary']['variant']
    if variant.startswith('minimum_distance_'):
        case = plan.make_sensitivity_variant(case, minimum_distance=float(variant.split('_')[-1]))
    elif variant.startswith('colocate_services_'):
        case = plan.make_sensitivity_variant(case, colocate_services=(3,4))
    x = {int(i): v for i,v in record['facilities'].items()}
    scenario = {int(s): c for s,c in record['worst_scenario'].items()}
    if set(x) != set(range(case['facility_count'])) or set(x.values()) - {0,1}:
        raise ValueError('Facility vector is incomplete or nonbinary')
    if sum(x.values()) < case['minimum_open_facilities'] or set(scenario) != set(range(case['service_count'])):
        raise ValueError('Facility minimum or scenario dimension is violated')
    if any(c not in case['configuration_sets'][s] for s,c in scenario.items()):
        raise ValueError('Unregistered configuration')
    if sum(c in case['heavy_configurations'][s] for s,c in scenario.items()) > record['gamma']:
        raise ValueError('Scenario exceeds Gamma')
    required = {(r['s'],r['c']):r['demand'] for r in record['pair_rules']}
    flows = [0]*len(scenario)
    loads = [0]*len(x)
    cost = sum(case['fixed_cost'][i]*v for i,v in x.items())
    for row in record['allocation']:
        i,s,v = row['i'], row['s'],row['value']
        if v < 0 or v != round(v) or i not in case['eligible_facilities'][s]:
            raise ValueError('Noninteger or ineligible allocation')
        flows[s] += v
        loads[i] += v
        cost += case['internal_unit_cost'][i,s]*v
    if any(load > case['capacity'][i]*x[i] for i,load in enumerate(loads)):
        raise ValueError('Facility capacity exceeded')
    for s,v in record['spot'].items():
        if v < 0 or abs(v-round(v)) > 1e-7:
            raise ValueError('Noninteger spot purchase')
        flows[int(s)] += round(v)
        cost += case['spot_price'][int(s)]*v
    if any(flows[s] != required[s,c] for s,c in scenario.items()):
        raise ValueError('Selected backup demand is not supplied')
    if abs(cost-record['robust_cost']) > 1e-6:
        raise ValueError('Reconstructed cost differs')
    summary = record['summary']
    if summary['status'] != 'OPTIMAL_CERTIFIED' or not summary['certified']:
        raise ValueError('Missing native certificate')
    if 'objective_risk' in summary:
        if summary['lower_bound_index'] != summary['upper_bound_index'] or cost > summary['effective_budget']+1e-7:
            raise ValueError('Budget or risk certificate failed')
    elif abs(summary['upper_bound']-summary['lower_bound']) > 1e-6:
        raise ValueError('Unclosed cost bound')


def verify(output, partial=False):
    evidence = plan.ROOT / 'reference/planning/solutions.json.gz'
    with gzip.open(evidence, 'rt', encoding='utf-8') as stream:
        expected = json.load(stream)
    budget_jobs = {f"baseline_budget/{job['id']}.json": job for job in plan.budget_jobs()}
    if budget_jobs.keys() != {rel for rel in expected if rel.startswith('baseline_budget/')}:
        raise ValueError('The budget schedule and reference records differ')
    checked, missing, errors, alternates = 0, [], [], []
    for rel, old in expected.items():
        path = output / 'planning' / rel
        if not path.is_file():
            missing.append(rel)
            continue
        record = plan.read(path)
        checked += 1
        try:
            if rel in budget_jobs:
                job = budget_jobs[rel]
                if record['job'] != job or record['summary']['initialization'] != job['initialization']:
                    raise ValueError('Budget record does not match the scheduled case, budget or initialization')
            primal(record)
            for name, value in old['summary'].items():
                actual = record['summary'][name]
                tol = 1e-12 if 'risk' in name else 1e-6
                if abs(actual-value) > tol:
                    raise ValueError(f'{name}: paper {value}, new {actual}')
            if 'fixed_facility_risk' in old and old['fixed_facility_risk'] != record.get('fixed_facility_risk'):
                v, w = old['fixed_facility_risk'],record.get('fixed_facility_risk')
                if v is None or w is None or abs(v-w)>1e-12:
                    raise ValueError(f'Baseline fixed-facility risk differs: {v} vs {w}')
            actual = decisions(record)
            differences = [name for name, value in old['decisions'].items() if actual[name] != value]
            if 'requirements' in differences:
                raise ValueError('Selected backup levels or demands differ')
            if differences:
                alternates.append(dict(record=rel, fields=differences))
        except (ValueError,KeyError,IndexError) as exc:
            errors.append(dict(record=rel,error=str(exc)))
    report = dict(expected=len(expected),checked=checked,missing=missing,errors=errors,
                  alternate_decisions=alternates,complete=not missing and not errors)
    plan.publish(output/'verification/planning.json',report)
    if errors or (missing and not partial):
        raise ValueError(f'{len(errors)} differences, {len(missing)} missing; see verification/planning.json')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=plan.ROOT/'outputs')
    parser.add_argument('--partial', action='store_true', help='Check completed records in an ongoing run.')
    args = parser.parse_args()
    report = verify(args.output, args.partial)
    print(f'{report["checked"]}/{report["expected"]} checked; {len(report["alternate_decisions"])} alternate decisions')
