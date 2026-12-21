"""Plot the published physical estimates, intervals and stopping replays."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


POLICIES = {
    "OrderEnvelope": ("DRO", "#155b88", "o"),
    "Emp_CVaR": ("CVaR", "#36805d", "s"),
    "SAA": ("SAA", "#ce712c", "^"),
}


def save(fig, folder, name):
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def stopping_figure(folder):
    data = pd.read_csv(folder / "stopping.csv")
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), layout="constrained")
    thresholds = (0.05, 0.025, 0.01)
    for col, (scale, k) in enumerate([("Small", 2), ("Medium", 5), ("Large", 10)]):
        g = data[data.scale.eq(scale)]
        for row, (metric, label) in enumerate(
            [
                ("n", "Observations at stop or censoring"),
                ("W1", "Wasserstein distance (time units)"),
            ]
        ):
            ax = axes[row, col]
            groups = [
                g[g.threshold.eq(eta) & g.repeat.gt(0)][metric] for eta in thresholds
            ]
            ax.boxplot(
                groups, tick_labels=[str(x) for x in thresholds], showfliers=True
            )
            original = (
                g[g.repeat.eq(0)].set_index("threshold").loc[list(thresholds), metric]
            )
            ax.scatter(
                [1, 2, 3],
                original,
                marker="x",
                color="#155b88",
                label="Original order",
                zorder=3,
            )
            ax.set(xlabel="Stopping threshold", ylabel=label, title=f"K = {k}")
            ax.legend(fontsize=8)
    save(fig, folder, "stopping_threshold_replay")
    rates = pd.read_csv(folder / "rates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained")
    for ax, (xname, fixed, value, xlabel) in zip(
        axes,
        [
            ("mttr", "mttf", 3000, "Mean time to repair"),
            ("mttf", "mttr", 20, "Mean time to failure"),
        ],
    ):
        for scale, k, y in [("Small", 2, 4), ("Medium", 5, 7), ("Large", 10, 11)]:
            s = rates[rates.scale.eq(scale) & rates[fixed].eq(value)].sort_values(xname)
            ax.plot(s[xname], s.mean_downtime, marker="o", label=f"K = {k}, y = {y}")
        ax.set(xlabel=xlabel, ylabel="Mean downtime (time units)")
        ax.legend(fontsize=8, frameon=False)
    save(fig, folder, "sensitivity_reliability_compact")


def physical_figures(folder):
    data = pd.read_csv(folder / "shift_summary.csv")
    for full in (False, True):
        maxima = (5, 2) if full else (2,)
        fig, axes = plt.subplots(
            len(maxima),
            3,
            figsize=(9.8, 2.9 * len(maxima)),
            squeeze=False,
            layout="constrained",
        )
        for row, maximum in enumerate(maxima):
            for ax, (family, label) in zip(
                axes[row],
                [
                    ("failure", "Failure rate"),
                    ("repair", "Mean repair time"),
                    ("combined", "Both"),
                ],
            ):
                scenarios = ["baseline"] + [
                    f"{family}_{n:02}" for n in range(1, maximum + 1)
                ]
                x = np.arange(maximum + 1)
                for method, (policy, color, marker) in POLICIES.items():
                    s = (
                        data[data.method.eq(method)]
                        .set_index("scenario")
                        .loc[scenarios]
                    )
                    ax.plot(
                        x, 100 * s.p, color=color, marker=marker, ms=4, label=policy
                    )
                    ax.fill_between(
                        x, 100 * s.lower, 100 * s.upper, color=color, alpha=0.15
                    )
                ax.axhline(5, color=".35", ls="--", lw=0.8)
                ax.set(
                    xlabel=f"{label} increase (%)",
                    ylabel="Maximum violation risk (%)",
                    xticks=x,
                    ylim=(0, 100 if maximum == 5 else 35),
                )
        axes[0, 0].legend(frameon=False)
        save(fig, folder, "physical_shift_full" if full else "physical_shift_main")
    typed = pd.read_csv(folder / "typed_summary.csv")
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
        "Opposing .25",
        "Opposing .50",
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(9.8, 4.3), sharey=True, layout="constrained"
    )
    for ax, k in zip(axes, [2, 5, 10]):
        selected = typed[typed.K.eq(k)]
        for j, (level, g) in enumerate(selected.groupby("backup_level")):
            policy = " / ".join(POLICIES[m][0] for m in POLICIES if m in set(g.method))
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
                marker=["o", "s"][j],
                capsize=2,
                label=f"y = {level}, {policy}",
            )
        ax.axvline(5, ls="--", lw=0.8, color=".3")
        ax.set(
            yticks=np.arange(7),
            yticklabels=labels,
            xlabel="Violation probability (%)",
            title=f"K = {k}",
            xlim=(-1, 104),
        )
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, frameon=False
        )
    axes[0].invert_yaxis()
    save(fig, folder, "heterogeneous_scenarios")
