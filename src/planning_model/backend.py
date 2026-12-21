"""Load the matching IBM Studio runtime and solve sparse linear stages with CPLEX."""

from __future__ import annotations

import ctypes
import importlib.metadata
import math
import os
from pathlib import Path
from time import perf_counter


def _studio_library() -> tuple[Path, object]:
    """Load the matching Studio DLL before the Python extension resolves its imports.

    Returns:
        The actual library path and a live Windows module handle.

    Raises:
        RuntimeError: If Studio is unavailable or another edition was already loaded.
    """
    version = importlib.metadata.version("cplex").split(".")
    library_name = "cplex" + "".join(version[:3]) + ".dll"
    explicit = os.environ.get("CPLEX_STUDIO_DIR")
    if explicit:
        roots = [Path(explicit)]
    else:
        roots = [Path(value) for key, value in os.environ.items() if key.startswith("CPLEX_STUDIO_DIR")]
        roots.extend(sorted((Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "IBM/ILOG").glob("CPLEX_Studio*")))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    for root in roots:
        path = (root / "cplex/bin/x64_win64" / library_name).resolve()
        if path.is_file():
            handle = ctypes.WinDLL(str(path))
            buffer = ctypes.create_unicode_buffer(32768)
            length = kernel.GetModuleFileNameW(kernel.GetModuleHandleW(library_name), buffer, len(buffer))
            if not length or Path(buffer.value).resolve() != path:
                raise RuntimeError(f"Expected {path}, but the process loaded {buffer.value}. Start a clean Python process.")
            return path, handle
    raise RuntimeError(f"Set CPLEX_STUDIO_DIR to the IBM Studio installation containing {library_name}.")


if os.name == "nt":
    STUDIO_DLL, _STUDIO_HANDLE = _studio_library()
else:
    # Unix installations use IBM's licensed Python API and its native library search path.
    STUDIO_DLL, _STUDIO_HANDLE = "CPLEX Python API", None
import cplex

SOLVER_ID = "CPLEX"


def configure_parameters(problem: cplex.Cplex, threads: int = 4) -> None:
    """Set and retain the numerical protocol used by the planning and recourse runs.

    Args:
        problem: Live CPLEX model in the Studio runtime.
        threads: Thread limit, with zero selecting the solver default.
    """
    params = problem.parameters
    params.threads.set(threads)
    params.mip.tolerances.mipgap.set(0.0)
    params.mip.tolerances.absmipgap.set(0.0)
    params.mip.tolerances.integrality.set(1e-9)
    params.simplex.tolerances.feasibility.set(1e-9)
    params.simplex.tolerances.optimality.set(1e-9)


class LinearModel:
    """Collect stage columns and sparse rows for bulk insertion into one native LP or MILP."""

    def __init__(self):
        self.names = []
        self.types = []
        self.upper_bounds = []
        self.objective = []
        self.maximize = False
        self.rows = []
        self.senses = []
        self.rhs = []
        self.row_names = []
        self.start = {}
        self.values = []

    def variable(self, name: str, kind: str = "C", upper: float = cplex.infinity, cost: float = 0.0) -> int:
        """Append a nonnegative column and return its zero-based native index."""
        index = len(self.names)
        self.names.append(name)
        self.types.append(kind)
        self.upper_bounds.append(1.0 if kind == "B" else float(upper))
        self.objective.append(float(cost))
        return index

    def row(self, name: str, terms, sense: str, rhs: float) -> None:
        """Append a named linear constraint using unique column/coefficient pairs."""
        columns, coefficients = [], []
        for index, weight in terms:
            if weight:
                columns.append(index)
                coefficients.append(float(weight))
        self.rows.append(cplex.SparsePair(columns, coefficients))
        self.senses.append(sense)
        self.rhs.append(float(rhs))
        self.row_names.append(name)


def solve_model(model: LinearModel, stage: str, log_directory: Path) -> dict[str, object]:
    """Solve one LP or MILP stage and record its incumbent, proof bound and raw statistics.

    Args:
        model: Sparse model whose values are populated only when CPLEX has a primal solution.
        stage: Stage identifier for the original solver log and audit row.
        log_directory: Destination for the per-stage CPLEX log.

    Returns:
        Normalized status, one-sided objective bound, dimensions, residuals, effective
        solver settings and native work counters. LP bounds require certified optimality.
    """
    from . import settings

    log_directory.mkdir(parents=True, exist_ok=True)
    n_integer = sum(kind != "C" for kind in model.types)
    with (log_directory / f"{stage}.md").open("w", encoding="utf-8") as log, cplex.Cplex() as problem:
        for stream in (problem.set_log_stream, problem.set_results_stream, problem.set_warning_stream, problem.set_error_stream):
            stream(log)
        configure_parameters(problem, settings.SOLVER_THREADS)
        # An explicit string of continuous types would change the native problem type from LP to MILP.
        problem.variables.add(obj=model.objective, ub=model.upper_bounds, names=model.names,
                              **({"types": "".join(model.types)} if n_integer else {}))
        problem.linear_constraints.add(lin_expr=model.rows, senses="".join(model.senses), rhs=model.rhs, names=model.row_names)
        if model.maximize:
            problem.objective.set_sense(problem.objective.sense.maximize)
        if model.start:
            problem.MIP_starts.add(cplex.SparsePair(list(model.start), list(model.start.values())),
                                   problem.MIP_starts.effort_level.auto, "facility_start")
        tick_start = problem.get_dettime()
        started = perf_counter()
        problem.solve()
        elapsed = perf_counter() - started
        ticks = problem.get_dettime() - tick_start
        sol = problem.solution
        code, status = sol.get_status(), sol.status
        names = {status.optimal: "OPTIMAL", status.MIP_optimal: "OPTIMAL",
                 status.infeasible: "INFEASIBLE", status.MIP_infeasible: "INFEASIBLE",
                 status.unbounded: "UNBOUNDED", status.MIP_unbounded: "UNBOUNDED",
                 status.infeasible_or_unbounded: "INFEASIBLE_OR_UNBOUNDED", status.MIP_infeasible_or_unbounded: "INFEASIBLE_OR_UNBOUNDED"}
        normalized = names.get(code, f"CPLEX_STATUS_{code}")
        model.values = sol.get_values() if sol.is_primal_feasible() else []
        objective = sol.get_objective_value() if model.values else None
        if n_integer:
            try:
                bound = sol.MIP.get_best_objective()
            except cplex.exceptions.CplexSolverError:
                bound = None
        else:
            bound = objective if normalized == "OPTIMAL" else None
        if bound is not None and (not math.isfinite(bound) or abs(bound) >= cplex.infinity):
            bound = None
        row_error = bound_error = int_error = None
        if model.values:
            slacks = sol.get_linear_slacks()
            row_error = max((max(0.0, -s) if direction == "L" else max(0.0, s)
                             if direction == "G" else abs(s) for s, direction in zip(slacks, model.senses)), default=0.0)
            bound_error = max((max(0.0, -v, v - limit) for v, limit in zip(model.values, model.upper_bounds)), default=0.0)
            int_error = max((abs(v - round(v)) for v, kind in zip(model.values, model.types) if kind != "C"), default=0.0)
        params = problem.parameters
        return dict(stage=stage, status=normalized, solver=SOLVER_ID, solver_version=problem.get_version(),
                    solver_library=str(STUDIO_DLL), native_status=code, native_status_text=sol.get_status_string(),
                    runtime_seconds=elapsed, deterministic_ticks=ticks, branch_nodes=sol.progress.get_num_nodes_processed() if n_integer else 0,
                    simplex_iterations=sol.progress.get_num_iterations(), variable_count=len(model.names),
                    integer_variable_count=n_integer, constraint_count=len(model.rows), objective_value=objective,
                    objective_bound=bound, constraint_violation=row_error, bound_violation=bound_error, integer_violation=int_error,
                    max_violation=max(row_error, bound_error, int_error) if model.values else None,
                    model_sense="MAXIMIZE" if model.maximize else "MINIMIZE",
                    solver_threads_parameter=params.threads.get(), solver_mip_gap_parameter=params.mip.tolerances.mipgap.get(),
                    solver_mip_gap_abs_parameter=params.mip.tolerances.absmipgap.get(),
                    solver_integrality_tolerance=params.mip.tolerances.integrality.get(),
                    solver_feasibility_tolerance=params.simplex.tolerances.feasibility.get(),
                    solver_optimality_tolerance=params.simplex.tolerances.optimality.get())
