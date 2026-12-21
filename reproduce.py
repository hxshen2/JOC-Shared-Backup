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


def execute(mode, out, resume, fingerprint):
    stamp = out/"run.json"
    with writer_lock(out):
        if stamp.exists():
            state = json.loads(stamp.read_bytes())
            if not resume or (state["mode"],state["release_sha256"])!=(mode,fingerprint):
                raise ValueError("Choose an empty output directory or resume the same release and mode.")
        else:
            if any(p.name!=".replication.lock" for p in out.iterdir()):
                raise ValueError("The requested output directory contains an unrelated or unregistered run.")
            state = dict(mode=mode,release_sha256=fingerprint,started=datetime.now(timezone.utc).isoformat(),
                platform=platform.platform(),python=sys.version,packages={
                    name:metadata.version(name) for name in ("cplex","numpy","scipy","pandas","matplotlib","numba","llvmlite")},
                stages={})
            write_state(stamp,state)
        if mode=="smoke":
            from src.smoke import run
            run(out)
        else:
            stages = [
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
            ]
            for name,module,args in stages:
                if resume and name in state["stages"]:
                    continue
                start = time.perf_counter()
                launch(module,*args)
                state["stages"][name] = dict(finished=datetime.now(timezone.utc).isoformat(),
                                              elapsed_seconds=time.perf_counter()-start)
                write_state(stamp,state)
            checks(out)
        state["finished"] = datetime.now(timezone.utc).isoformat()
        write_state(stamp,state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["smoke","full","verify"])
    parser.add_argument("--output",type=Path,help="Destination, defaults to outputs-smoke or outputs.")
    parser.add_argument("--resume",action="store_true",help="Continue the same registered interrupted run.")
    args=parser.parse_args()
    fingerprint=manifest()
    out=(args.output or ROOT/("outputs-smoke" if args.mode=="smoke" else "outputs")).resolve()
    if out==ROOT or out in ROOT.parents or any(out.is_relative_to(ROOT/p) for p in ("src","data","reference")):
        parser.error("Choose a dedicated results directory.")
    if args.mode=="verify":
        if not out.is_dir():
            parser.error("Supply the output directory of a completed full run.")
        checks(out)
    else:
        out.mkdir(exist_ok=True,parents=True)
        execute(args.mode,out,args.resume,fingerprint)


if __name__=="__main__":
    main()

