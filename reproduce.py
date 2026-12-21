"""Run the cloud-service backup allocation replication from the repository root."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def manifest():
    """Check the files used by the release and return the current manifest digest."""
    index = ROOT / "checksums.sha256"
    for line in index.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        with (ROOT/name).open("rb") as source:
            if hashlib.file_digest(source,"sha256").hexdigest()!=expected:
                raise ValueError(f"Checksum differs for {name}.")
    return hashlib.sha256(index.read_bytes()).hexdigest()


@contextmanager
def writer_lock(directory):
    """Leave a file for diagnosis; the OS releases its exclusive lock if a process exits."""
    stream = (directory/".replication.lock").open("a+b")
    if stream.tell()==0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        stream.close()
        raise RuntimeError(f"Another replication is using {directory}") from error
    try:
        yield
    finally:
        stream.close()


def write_state(target, state):
    scratch = target.with_suffix(".tmp")
    scratch.write_text(json.dumps(state,indent=2),encoding="utf-8")
    scratch.replace(target)


def launch(module, *args):
    cmd = [sys.executable,"-B","-X","utf8","-m",module,*map(str,args)]
    print(" ".join(cmd[3:]),flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def checks(out):
    for module, args in [
        ("src.planning_check",["--output",out]),
        ("src.simulation",["verify","--output",out/"simulation"]),
        ("src.gamma_report",["--output",out]),
        ("src.verification",["all","--output",out]),
        ("src.paper_checks",["--output",out]),
    ]:
        launch(module,*args)


def full_stages(out):
    """List the full run stages in execution order.

    Args:
        out: Root directory for the run.

    Returns:
        list: Tuples of stage name, module and command arguments.
    """
    return [
        ("calibration","src.catalog",["--output",out/"calibration"]),
        ("compact-input-time","src.catalog_timing",["--output",out/"calibration/compact_input_timing.csv"]),
        ("simulation","src.simulation",["all","--output",out/"simulation"]),
        ("fixed-designs","src.planning",["designs","--output",out]),
        ("network","src.planning",["network","--output",out]),
        ("gamma","src.planning",["gamma","--output",out]),
        ("direct-designs","src.planning",["direct","--output",out]),
        ("fixed-timing","src.planning",["fixed-timing","--output",out]),
        ("budget","src.planning",["budget","--output",out]),
        ("common-portfolios","src.evaluation",["--output",out]),
        ("direct-portfolios","src.evaluation",["--direct","--output",out]),
        ("attach-new-designs","src.simulation",["attach","--output",out/"simulation"]),
        ("tables-and-figures","src.paper",["all","--output",out]),
        ("site-choices","src.site_choices",["generate","--output",out]),
    ]


def has_other_results(out):
    """Identify archive and smoke outputs that cannot be part of a full run."""
    return any((out / name).exists() for name in ("verification/archive.json", "smoke.json", "evaluation_smoke"))


def read_state(out, mode, fingerprint, *, resume=False):
    """Validate a registered run before verifying or resuming it.

    Args:
        out: Locked output directory containing run.json.
        mode: Required run mode.
        fingerprint: Digest of the verified computational manifest.
        resume: Allow an interrupted run with a completed prefix of stages.

    Returns:
        dict: The validated run record.

    Raises:
        ValueError: The run is incompatible, malformed or missing required stages.
    """
    stamp = out / "run.json"
    if not stamp.is_file():
        raise ValueError("Expected a readable run.json file.")
    try:
        state = json.loads(stamp.read_bytes())
    except ValueError as error:
        raise ValueError("Invalid JSON in run.json.") from error
    if not isinstance(state, dict) or state.get("mode") != mode or state.get("release_sha256") != fingerprint:
        raise ValueError(f"Expected run.json for a {mode} run of this release.")

    # The driver records each stage only after its subprocess has succeeded.
    expected = [name for name, _, _ in full_stages(out)] if mode == "full" else []
    stages = state.get("stages")
    if not isinstance(stages, dict) or set(stages) != set(expected[:len(stages)]):
        raise ValueError("Invalid or out-of-sequence stages in run.json.")
    if "finished" in state and len(stages) != len(expected):
        raise ValueError("The completed run.json does not include all expected stages.")
    if not resume and "finished" not in state:
        raise ValueError("Incomplete run.json. Resume the interrupted run before verification.")

    # A stage name alone cannot establish completion.
    times = [state.get("started")]
    for name in expected[:len(stages)]:
        entry = stages[name]
        elapsed = entry.get("elapsed_seconds") if isinstance(entry, dict) else None
        if type(elapsed) not in (int, float) or not 0 <= elapsed < float("inf"):
            raise ValueError(f"Invalid elapsed_seconds for {name} in run.json.")
        times.append(entry.get("finished"))
    if "finished" in state:
        times.append(state["finished"])
    try:
        stamps = [datetime.fromisoformat(value) for value in times]
    except (TypeError, ValueError) as error:
        raise ValueError("Missing or invalid timestamp in run.json.") from error
    if any(t.tzinfo is None for t in stamps) or stamps != sorted(stamps):
        raise ValueError("Expected chronological timestamps with time zones in run.json.")
    return state


def execute(mode, out, resume, fingerprint):
    """Run the requested workflow under an exclusive output lock.

    Args:
        mode: Either "smoke" or "full".
        out: Existing directory for the results and run record.
        resume: Reuse completed stages of a compatible run.
        fingerprint: Digest of the verified computational manifest.

    Raises:
        ValueError: The directory or registration is incompatible with the run.
        RuntimeError: Another process holds the output lock.
        subprocess.CalledProcessError: A full run stage or verification fails.
    """
    stamp = out/"run.json"
    with writer_lock(out):
        if stamp.exists():
            if not resume:
                raise ValueError("Choose an empty output directory or resume the same release and mode.")
            if mode == "full" and has_other_results(out):
                raise ValueError("Use a separate directory for archive and smoke results.")
            state = read_state(out, mode, fingerprint, resume=True)
            # Resuming a completed run repeats the checks and must record their success anew.
            if "finished" in state:
                del state["finished"]
                write_state(stamp, state)
        else:
            if any(p.name!=".replication.lock" for p in out.iterdir()):
                raise ValueError("The requested output directory contains an unrelated or unregistered run.")
            state = dict(mode=mode,release_sha256=fingerprint,started=datetime.now(timezone.utc).isoformat(),
                platform=platform.platform(),python=sys.version,packages={
                    name:metadata.version(name) for name in ("cplex","numpy","scipy","pandas","matplotlib","numba","llvmlite","reportlab")},
                stages={})
            write_state(stamp,state)
        if mode=="smoke":
            from src.smoke import run
            run(out)
        else:
            for name,module,args in full_stages(out):
                if resume and name in state["stages"]:
                    continue
                start = time.perf_counter()
                launch(module,*args)
                state["stages"][name] = dict(finished=datetime.now(timezone.utc).isoformat(),
                                              elapsed_seconds=time.perf_counter()-start)
                write_state(stamp,state)
            # The completion timestamp covers all checks, which run under the existing lock.
            checks(out)
        state["finished"] = datetime.now(timezone.utc).isoformat()
        write_state(stamp,state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["smoke","archive","full","verify"])
    parser.add_argument("--output",type=Path,help="Directory for this run. Archive and smoke checks have separate defaults.")
    parser.add_argument("--resume",action="store_true",help="Continue the same registered interrupted run.")
    args=parser.parse_args()
    fingerprint=manifest()
    default = {"smoke":"outputs-smoke", "archive":"outputs-archive"}.get(args.mode,"outputs")
    out=(args.output or ROOT/default).resolve()
    if out==ROOT or out in ROOT.parents or any(out.is_relative_to(ROOT/p) for p in ("src","data","reference","validation","figures")):
        parser.error("Choose a dedicated results directory.")
    if args.mode=="archive":
        if args.resume:
            parser.error("Choose a new directory for archive replay.")
        out.mkdir(exist_ok=True,parents=True)
        with writer_lock(out):
            if any(f.name != ".replication.lock" for f in out.iterdir()):
                parser.error("Use an empty directory for archive replay.")
            from src.archive import replay
            replay(out, fingerprint)
    elif args.mode=="verify":
        if not out.is_dir():
            parser.error("Supply the output directory of a completed full run.")
        if args.resume:
            parser.error("Use full --resume to continue an interrupted run.")
        # Checks write reports, so hold the same lock through validation and all subprocesses.
        with writer_lock(out):
            if has_other_results(out):
                parser.error("Archive and smoke results cannot be verified as a full run.")
            stamp = out / "run.json"
            if stamp.exists() or stamp.is_symlink():
                read_state(out, "full", fingerprint)
            elif (out / "run.tmp").exists():
                parser.error("Incomplete run record. Check the interrupted run before verification.")
            elif not (out / "planning").is_dir():
                parser.error("Manual verification requires a full output directory containing planning/.")
            else:
                print("No run.json. Checking manual outputs without verifying their release or run history.",
                      file=sys.stderr, flush=True)
            checks(out)
    else:
        out.mkdir(exist_ok=True,parents=True)
        execute(args.mode,out,args.resume,fingerprint)


if __name__=="__main__":
    main()

