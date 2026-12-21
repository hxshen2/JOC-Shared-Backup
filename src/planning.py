"""Solve the published fixed-risk and budget models with IBM CPLEX."""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import csv
from functools import lru_cache
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import time
import uuid

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

if __package__:
    from .planning_model import model_extension
    from .planning_model.data import load_instance, load_risk_table, make_sensitivity_variant
    from .planning_model.model_original import solve_cost_ccg, solve_worst_cost
    from .planning_model.solver_core import project_demands, solve_network_recourse
else:
    from planning_model import model_extension
    from planning_model.data import load_instance, load_risk_table, make_sensitivity_variant
    from planning_model.model_original import solve_cost_ccg, solve_worst_cost
    from planning_model.solver_core import project_demands, solve_network_recourse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
METHODS = ('OrderEnvelope', 'Emp_CVaR', 'SAA', 'Mean')
SIZES = (500, 2000, 3000, 10000, 20000, 50000, 100000)
CASES = tuple(f'scale_{s}_ins_{i}' for s in range(3) for i in range(10))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     suffix='.tmp', delete=False) as stream:
        json.dump(data, stream, allow_nan=False, separators=(',', ':'), default=lambda x: x.item())
    os.replace(stream.name, path)


@contextmanager
def solver_scratch():
    """Keep transient CPLEX text logs under the current execution's workspace."""
    base = (Path(os.environ.get('PLANNING_SCRATCH', ROOT / 'outputs' / '.solver_logs'))).resolve()
    directory = base / uuid.uuid4().hex
    directory.mkdir(parents=True)
    try:
        yield directory
    finally:
        if directory.resolve().parent != base:
            raise ValueError('Unexpected solver log directory')
        shutil.rmtree(directory)


@lru_cache(maxsize=4)
def load_case(case_id):
    if case_id not in CASES:
        raise ValueError(f'Unknown planning instance {case_id!r}')
    return load_instance(DATA / 'instances' / case_id)


@lru_cache(maxsize=3)
def quick_thresholds(case_id):
    return load_risk_table(DATA / 'catalog/risk_thresholds' / (case_id + '.csv'))


@lru_cache
def row_numbers():
    with (DATA / 'catalog/physical_settings.csv').open(encoding='utf-8') as stream:
        return {(r['configuration_name'], int(r['backup_level'])): int(r['catalog_row'])
                for r in csv.DictReader(stream)}


@lru_cache
def implementation(stage):
    """Fingerprint the numerical functions actually loaded in this interpreter."""
    from importlib.metadata import version
    solver = ROOT / 'src/planning_model'
    functions = [design_record, active_allocation, load_case, row_numbers, solve_projection]
    modules = ['backend.py','settings.py','solver_core.py','data.py','model_original.py']
    if stage == 'baseline_budget':
        functions += [budget, quick_thresholds, reference_design]
        modules.append('model_extension.py')
    elif stage == 'direct':
        functions += [direct_training,projection_from_levels]
    else:
        functions += [run_fixed_job,calibrated_levels,projection_from_levels]
        if stage == 'gamma':
            functions.append(full_gamma)
    return dict(python=sys.version.split()[0],cplex=version('cplex'),threads=4,
        numerical_functions={f.__name__:hashlib.sha256(ast.dump(ast.parse(inspect.getsource(f))).encode()).hexdigest()
                             for f in functions},
        solver_modules={n:hashlib.sha256((solver/n).read_bytes()).hexdigest() for n in modules},
        calibration_module_sha256=hashlib.sha256((ROOT/'src/catalog.py').read_bytes()).hexdigest(),
        entry_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def design_name(case_id, method, n=3000, batch=0, epsilon=.05):
    return f'{method}_n{n}_b{batch}_eps{round(100*epsilon):03d}_{case_id}.json'


def calibration_module():
    if __package__:
        from . import catalog
    else:
        import catalog
    return catalog


def check_budget_inputs():
    """Verify identical threshold order, endpoints and 5% decisions before optimization."""
    catalog = calibration_module()
    import pandas as pd
    for case in CASES:
        rebuilt = catalog.risk_table(case)
        published = pd.read_csv(DATA / 'catalog/risk_thresholds' / (case + '.csv'))
        pd.testing.assert_frame_equal(rebuilt, published, check_exact=False, rtol=0, atol=5e-15)
        for table in (rebuilt, published):
            table['rank'] = table.required_risk.rank(method='dense')
        if not (rebuilt['rank'].equals(published['rank']) and
                (rebuilt.required_risk <= .05).equals(published.required_risk <= .05)):
            raise ValueError(f'Changed budget breakpoint order or 5% decisions for {case}')


@lru_cache(maxsize=80)
def calibrated_levels(n, batch, epsilon, method):
    frame = calibration_module().calibration(n=n, batch=batch, epsilon=epsilon, method=method)
    eligible = frame[frame.compatible].reset_index()
    return eligible.groupby('configuration_name').backup_level.min().to_dict()


def projection_from_levels(instance, selected):
    """Select each instance's demands from configuration-specific minimum backup counts."""
    demands = {pair: int(selected[name]) for pair, name in instance['configuration_names'].items()}
    return {'demands': demands, 'selected_levels': demands.copy(), 'invalid_pairs': ()}


def active_allocation(result):
    return [dict(i=int(i), s=int(s), value=int(round(v)))
            for (i, s), v in result['allocation'].items() if v]


def design_record(instance, result, projection, method, n, batch, epsilon):
    summary = result['summary']
    if summary['status'] != 'OPTIMAL_CERTIFIED' or not summary['certified']:
        raise ValueError('Model did not provide a certificate')
    pairs = []
    rows = row_numbers()
    for (s, c), demand in sorted(projection['demands'].items()):
        name = instance['configuration_names'][s, c]
        level = int(projection['selected_levels'][s, c])
        pairs.append(dict(s=s, c=c, level=level, demand=int(demand), config_name=name,
                          catalog_row=rows[name, level]))
    return dict(case_id=instance['case_id'], method=method, n=n, batch=batch, epsilon=epsilon,
                gamma=instance['gamma'], facilities=result['facility_decision'],
                worst_scenario=result['worst_scenario'], pair_rules=pairs,
                robust_cost=summary.get('objective_value', summary.get('total_cost')),
                fixed_cost=summary['fixed_facility_cost'], summary=summary,
                allocation=active_allocation(result), spot=result['spot'])


def solve_projection(instance, projection, method, *, n=3000, batch=0, epsilon=.05, checkpoints=False):
    """Return one certified fixed-risk design, with integer recourse and its cost components."""
    if method not in METHODS or projection['invalid_pairs']:
        raise ValueError('Invalid policy or infeasible capacity projection')
    with solver_scratch() as directory:
        start = time.perf_counter()
        result = solve_cost_ccg(instance, projection, Path(directory), method=method,
                                checkpoint_directory=directory/'checkpoints' if checkpoints else None)
        elapsed = time.perf_counter() - start
    record = design_record(instance, result, projection, method, n, batch, epsilon)
    record['solve_seconds'] = elapsed
    if abs(record['robust_cost'] - result['summary']['lower_bound']) > 1e-6:
        raise ValueError('Fixed-risk certificate gap exceeds the protocol tolerance')
    return record


def reference_design(output, case_id):
    path = output / 'budget_reference' / (case_id + '.json')
    if not path.exists():
        instance = load_case(case_id)
        projection = project_demands(instance, quick_thresholds(case_id), .05)
        publish(path, solve_projection(instance, projection, METHODS[0]))
    return read(path)


def budget(output, job):
    if job not in budget_jobs():
        raise ValueError('Unregistered budget job')
    case_id = job['case_id']
    instance, risk = load_case(case_id), quick_thresholds(case_id)
    reference = reference_design(output, case_id)
    fixed = scenario = None
    if job['initialization'] == 'reference':
        fixed = {int(k): v for k, v in reference['facilities'].items()}
        scenario = {int(k): v for k, v in reference['worst_scenario'].items()}
    with solver_scratch() as directory:
        start = time.perf_counter()
        result = model_extension.solve_extension(instance, risk, job['beta'] * reference['robust_cost'],
            Path(directory), initialization=job['initialization'], reference_x=fixed, reference_scenario=scenario)
        elapsed = time.perf_counter() - start
    summary = result['summary']
    if summary['lower_bound_index'] != summary['upper_bound_index'] or summary['total_cost'] > summary['effective_budget']:
        raise ValueError('Budget bound or recovered cost failed certification')
    projection = project_demands(instance, risk, summary['objective_risk'])
    record = design_record(instance, result, projection, METHODS[0], 3000, 0, .05)
    record.update(job=job, solve_seconds=elapsed)
    reference_trace = [r for r in result['fixed_threshold_trace'] if r['outer_iteration'] == 0]
    feasible = [r['threshold'] for r in reference_trace if r['classification'] == 'FEASIBLE']
    record['fixed_facility_risk'] = min(feasible) if feasible else None
    publish(output / 'baseline_budget' / (job['id'] + '.json'), record)


def schedule():
    return read(DATA / 'instances/experiment_schedule.json')


def budget_jobs():
    """Keep the cold runs and the fixed-facility and frontier studies in the frozen schedule."""
    stages = schedule()
    return stages['budget'] + [job for job in stages['dense'] if job['initialization'] == 'reference']


def fresh_launch(stage, out, job):
    """Use a fresh interpreter and CPLEX environment for every timed launch."""
    subprocess.run([sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()), 'worker',
                    '--output', str(out), '--task', stage, '--job', json.dumps(job)], check=True)


def run_budget(out, smoke=False):
    check_budget_inputs()
    jobs = budget_jobs()
    if smoke:
        jobs = [job for job in jobs if job['case_id'] == CASES[0] and job['beta'] == 1
                and job['initialization'] == 'cold']
    kind = 'baseline_budget'
    for idx, job in enumerate(jobs, 1):
        path = out / 'planning' / kind / (job['id'] + '.json')
        if not path.exists():
            fresh_launch(kind, out, job)
        print(f'{kind} {idx}/{len(jobs)} {job["id"]}', flush=True)


def budget_example(out, beta=1.):
    """Solve the first six-service budget case using its supplied threshold table."""
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError('The budget multiplier must be finite and positive')
    case_id = 'scale_0_ins_0'
    instance = load_case(case_id)
    risk = quick_thresholds(case_id)
    projection = project_demands(instance, risk, .05)
    if projection['invalid_pairs']:
        raise ValueError('The 5% reference is infeasible for the given thresholds')
    with solver_scratch() as logs:
        reference = solve_cost_ccg(instance, projection, logs/'reference', method=METHODS[0])
        baseline_cost = reference['summary']['objective_value']
        result = model_extension.solve_extension(instance, risk, beta*baseline_cost, logs/'cold',
            initialization='cold', reference_x=None, reference_scenario=None)
    cold = dict(summary=result['summary'], facilities=result['facility_decision'],
                worst_scenario=result['worst_scenario'], allocation=active_allocation(result),
                spot=result['spot'])
    record = dict(case_id=case_id, beta=beta, baseline_cost=baseline_cost, starts={'cold': cold})
    publish(out/'budget-example.json',record)
    print(f'{case_id}, beta={beta:g}, optimal risk={cold["summary"]["objective_risk"]:.8f}',flush=True)


def fixed_job(case_id, method, n=3000, batch=0, epsilon=.05):
    return dict(case_id=case_id, method=method, n=n, batch=batch, epsilon=epsilon)


def run_fixed_job(output, job, stage):
    case_id, method = job['case_id'], job['method']
    n, batch, epsilon = job.get('n', 3000), job.get('batch', 0), job.get('epsilon', .05)
    name = design_name(case_id, method, n, batch, epsilon)
    path = output / stage / (job['id'] + '.json' if 'id' in job else name)
    if path.exists():
        return read(path)
    instance = load_case(case_id)
    variant = job.get('variant', 'baseline')
    if variant in ('D3','D7'):
        instance = make_sensitivity_variant(instance, minimum_distance=int(variant[1:]))
    elif variant == 'colocation':
        instance = make_sensitivity_variant(instance, colocate_services=(3,4))
    if 'gamma' in job:
        instance = dict(instance, gamma=job['gamma'])
    projection = projection_from_levels(instance, calibrated_levels(n, batch, epsilon, method))
    record = solve_projection(instance, projection, method, n=n, batch=batch, epsilon=epsilon,
                              checkpoints=stage=='timing')
    record['job'] = job
    publish(path, record)
    return record


def design_jobs():
    for epsilon in (.05, .01, .03, .10):
        for batch in range(3):
            for method in (METHODS if epsilon == .05 else METHODS[:3]):
                for case in CASES:
                    yield fixed_job(case, method, batch=batch, epsilon=epsilon)
    for n in SIZES:
        if n != 3000:
            for method in METHODS[:3]:
                for case in CASES:
                    yield fixed_job(case, method, n=n)


def full_gamma(output, cases=CASES):
    """Evaluate the full heavy-configuration domain at the three policies' fixed designs."""
    counts = np.load(DATA / 'catalog/holdout_counts.npy', allow_pickle=False)
    for case in cases:
        inst = load_case(case)
        full = dict(inst, gamma=inst['service_count'])
        for method in METHODS[:3]:
            for batch in range(3):
                name = design_name(case, method, batch=batch)
                path = output / 'gamma/full_domain' / name
                if path.exists():
                    continue
                design = run_fixed_job(output, fixed_job(case, method, batch=batch), 'designs')
                fixed = {int(k): v for k, v in design['facilities'].items()}
                demands = {(r['s'],r['c']):r['demand'] for r in design['pair_rules']}
                with solver_scratch() as logs:
                    worst = solve_worst_cost(full, fixed, demands, 'full_gamma', logs)
                    recourse = solve_network_recourse(full, fixed, worst['scenario'], demands, 'full_gamma_integer', logs)
                if abs(worst['worst_recourse_bound'] - recourse['total_recourse_cost']) > 1e-6:
                    raise ValueError('Full-domain max-cost and integer recourse bounds differ')
                failure = [max(int(counts[r['catalog_row']]) for r in design['pair_rules'] if r['s'] == s)
                           for s in range(full['service_count'])]
                internal = round(sum(recourse['allocation'].values()))
                spot = round(sum(recourse['spot'].values()))
                cost = design['fixed_cost'] + recourse['total_recourse_cost']
                publish(path, dict(case_id=case, method=method, batch=batch, service_count=inst['service_count'],
                    gamma=full['gamma'], original_robust_cost=design['robust_cost'], worst_total_cost=cost,
                    cost_increase_over_design=cost / design['robust_cost'] - 1,
                    internal_vm_count=internal, spot_vm_count=spot, spot_fraction=spot/(internal+spot),
                    minimum_service_sla=1-max(failure)/100000,
                    failure_fraction=sum(k > 5000 for k in failure)/len(failure), scenario=worst['scenario']))
        if case.endswith('_ins_0'):
            for percent in (20,100):
                g = max(1, percent*inst['service_count']//100)
                run_fixed_job(output, dict(fixed_job(case, METHODS[0]), gamma=g,
                    id=f'pct{percent}/{case}'), 'gamma/replanning')


def direct_training(output):
    """Recalibrate and plan each timed policy from newly simulated, shared CTMC draws."""
    catalog = calibration_module()
    values = np.load(output.parent / 'simulation/training/catalog.npy', mmap_mode='r', allow_pickle=False)
    table = catalog.physical_settings()
    for case in CASES[::10]:
        instance = load_case(case)
        subset = table[table.configuration_name.isin(set(instance['configuration_names'].values()))]
        for n in (3000,5000):
            m, _, coefficient = catalog.parameters(n,.05)
            for method in METHODS:
                path = output / 'direct' / design_name(case, method, n)
                if path.exists():
                    continue
                started = time.perf_counter()
                draws = np.array(values[subset.catalog_row.to_numpy(),:n])
                read_seconds = time.perf_counter() - started
                if draws.shape != (len(subset), n) or draws.min() < 0 or draws.max() > 10000:
                    raise ValueError('Training sample contains missing or invalid physical settings')
                started = time.perf_counter()
                if method == 'Mean':
                    accepted = draws.sum(axis=1, dtype=np.int64) <= 500*n
                elif method == 'SAA':
                    accepted = (draws >= 500).sum(axis=1) <= m
                else:
                    tail = np.sort(draws, axis=1)[:,-m:].astype(np.int64)
                    if method == 'Emp_CVaR':
                        accepted = tail.sum(axis=1) <= 500*m
                    else:
                        distance = np.maximum(500-tail, 0)
                        raw = distance.sum(axis=1) >= coefficient*distance[:,0] + 1
                        accepted = raw.copy()
                        for positions in subset.groupby('configuration_name',sort=False).indices.values():
                            index = positions[np.argsort(subset.backup_level.to_numpy()[positions])[::-1]]
                            accepted[index] = np.logical_and.accumulate(raw[index])
                levels = subset[accepted].groupby('configuration_name').backup_level.min().to_dict()
                projection = projection_from_levels(instance, levels)
                prep_seconds = time.perf_counter() - started
                record = solve_projection(instance, projection, method, n=n, checkpoints=True)
                record['phase_seconds'] = dict(input_read=read_seconds, calibration_projection=prep_seconds,
                                                planning=read_seconds+prep_seconds+record['solve_seconds'])
                publish(path, record)


def run_study(out, stage, cases=CASES):
    output = out / 'planning'
    if stage == 'full':
        for phase in ('designs','network','gamma','direct','fixed-timing'):
            run_study(out, phase)
        run_budget(out)
    elif stage == 'designs':
        jobs = [job for job in design_jobs() if job['case_id'] in cases]
        for index, job in enumerate(jobs, 1):
            run_fixed_job(output, job, 'designs')
            if index % 10 == 0:
                print(f'Fixed-risk and sample-size designs {index}/{len(jobs)}', flush=True)
    elif stage == 'fixed-timing':
        for job in schedule()['fixed_timing']:
            if not (output / 'timing' / (job['id'] + '.json')).exists():
                fresh_launch('timing',out,job)
    elif stage == 'network':
        for job in schedule()['network']:
            run_fixed_job(output, dict(job, method=METHODS[0]), 'network')
    elif stage == 'gamma':
        full_gamma(output, cases)
    elif stage == 'direct':
        direct_training(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke','budget-example','budget','worker','designs','fixed-timing','network','gamma','direct','full'))
    parser.add_argument('--output', type=Path, default=ROOT/'outputs')
    parser.add_argument('--task', choices=('baseline_budget','timing'))
    parser.add_argument('--job')
    parser.add_argument('--shard', type=int, choices=range(3),
                        help='Untimed designs/Gamma only. Assign case indices modulo three.')
    parser.add_argument('--beta',type=float, default=1.,help='Budget multiplier for budget-example.')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.shard is not None and args.stage not in ('designs','gamma'):
        parser.error('A shard may be used only for untimed designs or Gamma evaluation.')
    os.environ['PLANNING_SCRATCH'] = str(out / '.solver_logs')
    if args.stage == 'budget-example':
        budget_example(out,args.beta)
    elif args.stage == 'worker':
        job = json.loads(args.job)
        if (out/'.pause-timed-planning').exists():
            raise SystemExit('Timed dispatch is paused; the previous worker has finished.')
        started = time.time()
        version = implementation(args.task)
        if args.task == 'baseline_budget':
            budget(out/'planning', job)
        else:
            run_fixed_job(out/'planning', job, args.task)
        publish(out/'provenance/planning'/args.task/(job['id']+'.json'), dict(
            job=job, started_unix=started, finished_unix=time.time(), implementation=version))
    elif args.stage in ('budget','smoke'):
        run_budget(out, smoke=args.stage == 'smoke')
    else:
        started = time.time()
        version = implementation(args.stage)
        cases = CASES if args.shard is None else CASES[args.shard::3]
        run_study(out, args.stage, cases)
        label = args.stage if args.shard is None else f'{args.stage}-shard{args.shard}'
        publish(out/'provenance/planning'/(label+'.json'), dict(cases=cases,
            stage=args.stage, started_unix=started, finished_unix=time.time(), implementation=version))


if __name__ == '__main__':
    main()
