"""Draw Figures 5 to 7 of the Supplement from simulation results or package archives."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


POLICIES = {
    "OrderEnvelope": ("DRO", "#205e92", "o"),
    "Emp_CVaR": ("CVaR", "#727b2e", "^"),
    "SAA": ("SAA", "#b4436a", "d"),
}
STYLE = {
    "font.size": 9,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
}


def save(fig, folder, name, *, padding=0.04):
    """Save a PDF and close the figure.

    Args:
        fig: Matplotlib figure.
        folder: Simulation output directory.
        name: PDF filename without its extension.
        padding: Margin in inches, or None to retain the complete figure canvas.
    """
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    options = {} if padding is None else dict(bbox_inches="tight", pad_inches=padding)
    fig.savefig(figures / f"{name}.pdf", **options)
    plt.close(fig)


@plt.rc_context(STYLE)
def stopping_figure(folder, *, archive=False):
    """Draw the stopping replay box plots in Supplement Figure 7.

    Args:
        folder: Simulation directory containing stopping.csv and receiving figures.
        archive: Read packaged replays and recover scale names from the sample manifest.
    """
    if archive:
        from ..simulation import REFERENCE, load_manifest

        groups = pd.DataFrame(load_manifest("sample_groups.json.gz"))
        data = pd.read_csv(REFERENCE / "stopping.csv")
        data["scale"] = data.catalog_row.map(groups.set_index("catalog_row").scale)
    else:
        data = pd.read_csv(folder / "stopping.csv")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    thresholds = (0.05, 0.025, 0.01)
    for col, (scale, k) in enumerate([("Small", 2), ("Medium", 5), ("Large", 10)]):
        g = data[data.scale.eq(scale)]
        for row, (metric, label) in enumerate(
            [
                ("n", "Retained paths at stop/censoring"),
                ("W1", "W1 to disjoint reference (time units)"),
            ]
        ):
            ax = axes[row, col]
            # Repeat zero is the original order and stays outside the permutation boxes.
            samples = [
                g[g.threshold.eq(eta) & g.repeat.gt(0)][metric] for eta in thresholds
            ]
            ax.boxplot(samples, tick_labels=[str(x) for x in thresholds])
            original = (
                g[g.repeat.eq(0)].set_index("threshold").loc[list(thresholds), metric]
            )
            ax.scatter(
                [1, 2, 3],
                original,
                marker="x",
                color="#245580",
                label="Original order",
                zorder=3,
            )
            ax.set(xlabel="Stopping threshold", ylabel=label, title=f"K = {k}")
            ax.grid(alpha=0.18)
            ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, folder, "stopping_threshold_replay", padding=0.1)


def _shift_figure(folder, data):
    """Plot maximum service risks and simultaneous intervals in Supplement Figure 5.

    Args:
        folder: Simulation directory receiving the figure.
        data: One row per scenario and method, with p, lower and upper in probability units.
    """
    columns = [
        ("repair", "MTTF = 3,000", "Mean time to repair"),
        ("failure", "MTTR = 20", "Mean time to failure"),
        ("combined", "Joint change", "Increase in failure rate and MTTR (%)"),
    ]
    risks = data.set_index(["method", "scenario"])
    fig, axes = plt.subplots(2, 3, figsize=(9.26, 6.08), sharey="row")
    fig.subplots_adjust(
        left=0.075, right=0.993, top=0.897, bottom=0.085, wspace=0.145, hspace=0.44
    )
    for row, (maximum, top, step) in enumerate([(5, 100, 20), (2, 35, 5)]):
        for col, (family, title, xlabel) in enumerate(columns):
            ax = axes[row, col]
            increases = np.arange(maximum + 1)
            # MTTF increases to the right, so the baseline belongs at the right endpoint.
            if family == "failure":
                increases = increases[::-1]
                x = 3000 / (1 + increases / 100)
                ticks = [f"{v:,.2f}" if row and v != 3000 else f"{v:,.0f}" for v in x]
            elif family == "repair":
                x = 20 * (1 + increases / 100)
                ticks = [f"{v:.1f}" for v in x]
            else:
                x = increases
                ticks = [str(v) for v in x]
            # Align each curve and its interval with the unrounded physical coordinates.
            scenarios = [f"{family}_{i:02}" if i else "baseline" for i in increases]
            for method, (policy, color, marker) in POLICIES.items():
                s = risks.loc[method].loc[scenarios]
                ax.plot(
                    x, 100 * s.p, color=color, marker=marker, ms=4.8,
                    mew=0.4, lw=1.15, label=policy,
                )
                ax.fill_between(
                    x, 100 * s.lower, 100 * s.upper, color=color, alpha=0.125, linewidth=0
                )
            ax.axhline(
                5, color=".25", dashes=(3, 3), lw=0.8, label="5% limit", zorder=1.5
            )
            ax.margins(x=12 / 163)
            ax.set_xticks(x, ticks)
            ax.set(ylim=(0, top), yticks=np.arange(0, top + 1, step))
            ax.tick_params(length=2, labelsize=9.7)
            ax.grid(axis="x", color=".91", linewidth=0.4)
            ax.grid(axis="y", color=".88", linewidth=0.45)
            letter = "abcdef"[3 * row + col]
            suffix = ", detail" if row else ""
            ax.set_title(f"({letter}) {title}{suffix}", fontsize=11.5, pad=8)
            ax.set_xlabel(xlabel, fontsize=10, labelpad=5)
    fig.supylabel("Maximum service violation probability (%)", x=0.006, fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.53, 1.005),
        ncols=4, frameon=False, fontsize=10.5, handlelength=1.7, handletextpad=0.5,
    )
    save(fig, folder, "physical_shift_full", padding=None)


@plt.rc_context(STYLE)
def physical_figures(folder, *, archive=False):
    """Draw the shift and heterogeneity plots in Supplement Figures 5 and 6.

    Args:
        folder: Simulation directory containing shift_summary.csv and typed_summary.csv
            and receiving the figures.
        archive: Use packaged shift summaries, capacity choices and physical counts.
    """
    if archive:
        from ..simulation import DATA, REFERENCE, intervals

        shifts = pd.read_csv(REFERENCE / "shift_summary.csv")
        counts = pd.read_csv(REFERENCE / "heterogeneous.csv.gz")
        levels = pd.read_csv(DATA / "typed_policy_levels.csv")
        # Figure 6 uses pointwise intervals and reuses one sample for policies at the same level.
        typed = levels.merge(intervals(counts, family=1), on=["K", "backup_level"])
    else:
        shifts = pd.read_csv(folder / "shift_summary.csv")
        typed = pd.read_csv(folder / "typed_summary.csv")
    _shift_figure(folder, shifts)
    order = [
        ("baseline", 0),
        ("failure", 0.25),
        ("failure", 0.5),
        ("repair", 0.25),
        ("repair", 0.5),
        ("opposite", 0.25),
        ("opposite", 0.5),
    ]
    labels = [
        "Baseline",
        "Failure .25",
        "Failure .50",
        "Repair .25",
        "Repair .50",
        "Opposite .25",
        "Opposite .50",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 4.7), sharey=True, layout="constrained")
    for ax, k in zip(axes, [2, 5, 10]):
        selected = typed[typed.K.eq(k)]
        for j, (level, g) in enumerate(selected.groupby("backup_level")):
            policy = " / ".join(POLICIES[m][0] for m in POLICIES if m in set(g.method))
            # Plot one estimate per distinct capacity and list all its policies in the legend.
            cells = (
                g.drop_duplicates(["scenario", "h"])
                .set_index(["scenario", "h"])
                .loc[order]
            )
            p, low, high = (cells[c].to_numpy() * 100 for c in ("p", "lower", "upper"))
            ax.errorbar(
                p,
                np.arange(7) + (j - 0.5) * 0.20,
                xerr=[p - low, high - p],
                ls="",
                marker=["s", "o"][j],
                color=["#d17b21", "#155b88"][j],
                markersize=4,
                capsize=2,
                label=f"y={level}: {policy}",
            )
        ax.axvline(5, ls="--", lw=0.8, color="#444444")
        ax.grid(axis="x", alpha=0.15)
        ax.set(
            yticks=np.arange(7),
            yticklabels=labels,
            xlabel="Violation probability (%)",
            title=f"K = {k}; 1,000 VMs per VNF",
            xlim=(-1, 104),
        )
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.4, frameon=False
        )
    axes[0].invert_yaxis()
    save(fig, folder, "heterogeneous_scenarios")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output root")
    folder = parser.parse_args().output / "simulation"
    physical_figures(folder, archive=True)
    stopping_figure(folder, archive=True)
