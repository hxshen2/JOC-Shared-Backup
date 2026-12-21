"""Rebuild the submission figures and selected checks without a solver or new paths."""
import json

from . import author_timing, catalog, paper, simulation, site_choices
from .physical.analytic import verify_homogeneous
from .physical.checks import check_tables
from .physical.figures import physical_figures


def replay(out, fingerprint):
    """Reconstruct selected results from compact inputs and archived decisions.

    Args:
        out: Empty output directory held by the replication driver.
        fingerprint: Verified SHA-256 digest of the computational manifest.

    Raises:
        ValueError: A calibration, statistical comparison or figure check fails.
    """
    papers = out / "paper"
    simulations = out / "simulation"
    papers.mkdir()
    # Reuse the same grid calculations and ordered stopping test as a full run.
    calibration = catalog.verify(out / "calibration")
    simulation.run("sampling", simulations)
    statistics = check_tables(simulations, simulation.REFERENCE, sampling_only=True)
    paper.sharing_results(out, papers)

    # Reuse archived decisions only in this mode. Keep observations on a new run separate.
    paper.archived_figures(papers)
    physical_figures(simulations, archive=True)
    site_choices.generate(out, archive=True)
    sites = site_choices.verify(out, archive=True)
    times = author_timing.check(out)
    analytic = verify_homogeneous()

    diagrams = [
        papers / (name + ".pdf") for name in (
            "budget_frontier", "site_choices_decomposed", "shared_allocation",
            "network_settings", "nested_sample_size",
        )
    ] + [
        simulations / "figures" / (name + ".pdf") for name in (
            "physical_shift_full", "heterogeneous_scenarios", "stopping_threshold_replay",
        )
    ]
    for path in diagrams:
        if not path.read_bytes().startswith(b"%PDF-") or path.stat().st_size < 1000:
            raise ValueError(f"Incomplete figure at {path}")

    record = dict(
        mode="archive", passed=True, release_sha256=fingerprint,
        scope="Archived plans, means and timing records. No fresh solves or simulated paths.",
        calibration=calibration, sampling=statistics, site_comparisons=sites,
        author_timing=times, homogeneous_analytic=analytic,
        figures=[p.relative_to(out).as_posix() for p in diagrams],
    )
    target = out / "verification/archive.json"
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(target, "PASS", flush=True)
