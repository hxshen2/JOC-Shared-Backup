"""Replay the sampling rule and reconstruct historical distribution summaries."""

import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def stopping_times(values, thresholds):
    """First sample size satisfying the Java update-before-check rule.

    Check the changed cell first. Its failure rules out that threshold without
    scanning other cells; when it passes, check every occupied cell. New bins
    defer all stopping and a zero-variance 0/0 term is ignored, as in Java.
    """
    counts = np.bincount(values[:1000], minlength=10001)
    stops = np.zeros(len(thresholds), dtype=np.int64)
    for idx in range(1000, len(values)):
        tick = values[idx]
        previous = counts[tick]
        counts[tick] += 1
        if previous == 0:
            continue
        n = idx + 1
        seeded_max = relative_change(previous, previous + 1, n)
        if not np.any((stops == 0) & (seeded_max <= thresholds)):
            continue
        worst = seeded_max
        for j, k in enumerate(counts):
            if j != tick and k:
                worst = max(worst, relative_change(k, k, n))
        for t, eta in enumerate(thresholds):
            if stops[t] == 0 and worst <= eta:
                stops[t] = n
        if np.all(stops > 0):
            break
    return stops


@njit(cache=True)
def relative_change(before, after, n):
    old_mean = before / (n - 1)
    new_mean = after / n
    old_var = (n - 1) / (n - 2) * old_mean * (1 - old_mean)
    new_var = n / (n - 1) * new_mean * (1 - new_mean)
    var_change = (
        abs(new_var - old_var) / old_var if old_var else (np.inf if new_var else 0.0)
    )
    return max(abs(new_mean - old_mean) / old_mean, var_change)


def w1(counts, ref):
    """On a uniform grid, W1 equals grid spacing times the CDF distance sum."""
    return np.abs(np.cumsum(counts / counts.sum() - ref / ref.sum())[:-1]).sum() / 10


def sampling(data, output, groups):
    rows, convergence = [], []
    etas = np.array([0.05, 0.025, 0.01])
    rates = pd.read_csv(data / "rate_settings.csv")
    with np.load(data / "sample_statistics.npz", allow_pickle=False) as values:
        for spec in groups:
            scale = spec["scale"]
            ref = values[f"{scale}_reference"]
            running = np.zeros(ref.shape, dtype=np.uint64)
            for n, increment in zip(
                spec["endpoints"], values[f"{scale}_increments"], strict=True
            ):
                running += increment
                if running.sum() != n or ref.sum() != 200000:
                    raise ValueError("Inconsistent convergence-sample count")
                convergence.append(
                    dict(
                        scale=scale,
                        training_prefix_count=n,
                        w1_distance=w1(running, ref),
                    )
                )
            series = values[f"{scale}_stopping_order"].astype(np.int64)
            ref = values[f"{scale}_stopping_reference"]
            if len(series) != 100000 or ref.sum() != 100000:
                raise ValueError("Incomplete stopping stream or independent reference")
            for repeat in range(21):
                x = (
                    series
                    if repeat == 0
                    else series[
                        np.random.default_rng(2026102500 + repeat).permutation(
                            len(series)
                        )
                    ]
                )
                stops = stopping_times(x, etas)
                for eta, stop in zip(etas, stops):
                    n = stop if stop else len(x)
                    counts = np.bincount(x[:n], minlength=10001)
                    rows.append(
                        dict(
                            scale=scale,
                            configuration=spec["configuration"],
                            catalog_row=spec["catalog_row"],
                            repeat=repeat,
                            threshold=eta,
                            stopped=bool(stop),
                            n=n,
                            W1=w1(counts, ref),
                        )
                    )
        java = []
        for primary, backup in [(600, 9), (3500, 34), (9500, 81)]:
            j, c = [values[f"{key}_{primary}_{backup}"] for key in ("java", "ctmc")]
            jp = j[500:].sum() / j.sum()
            cp = c[500:].sum() / c.sum()
            se = np.sqrt(jp * (1 - jp) / j.sum() + cp * (1 - cp) / c.sum())
            java.append(
                dict(
                    primary=primary,
                    backup=backup,
                    java_probability=jp,
                    ctmc_probability=cp,
                    difference_approx_95_lower=jp - cp - 1.96 * se,
                    difference_approx_95_upper=jp - cp + 1.96 * se,
                )
            )
        for i in rates.index:
            counts = values[f"rates_{i}"]
            ticks = np.repeat(np.arange(len(counts)), counts.astype(np.int64))
            rates.loc[i, ["mean_downtime", "p95_downtime"]] = [
                ticks.mean() / 10,
                np.quantile(ticks, 0.95) / 10,
            ]
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "stopping.csv", index=False)
    frame.groupby(["scale", "threshold"], as_index=False).agg(
        n_median=("n", "median"), W1_mean=("W1", "mean"), stops=("stopped", "sum")
    ).to_csv(output / "stopping_summary.csv", index=False)
    pd.DataFrame(convergence).to_csv(output / "convergence.csv", index=False)
    pd.DataFrame(java).to_csv(output / "java_ctmc.csv", index=False)
    rates.to_csv(output / "rates.csv", index=False)
    matched_sharing(data, output)
    from .figures import stopping_figure

    stopping_figure(output)


def matched_sharing(data, output):
    """Give each of 100 replications equal weight, at each matched capacity."""
    reps = pd.read_csv(data / "sharing_replications.csv.gz")
    keys = [
        "configuration_name",
        "vnf_count",
        "per_vnf_backup_level",
        "total_backup_level",
        "mechanism",
    ]
    if (
        reps.duplicated(keys + ["replication"]).any()
        or not reps.groupby(keys).size().eq(100).all()
    ):
        raise ValueError("Each setting needs 100 distinct replications")
    reps["mean_downtime"] = reps.sum_ticks / (10 * reps.sample_count)
    for limit in (500, 1000):
        reps[f"safe_{limit}"] = reps[f"below_{limit}"] / reps.sample_count
    summary = reps.groupby(keys, as_index=False)[
        ["mean_downtime", "safe_1000", "safe_500"]
    ].mean()
    summary.to_csv(output / "sharing_by_capacity.csv", index=False)
    two = summary[
        summary.configuration_name.eq("m2n[1000 1000]")
        & summary.total_backup_level.isin([16, 20, 22, 24, 26, 28])
    ]
    wide = two.pivot(
        index="total_backup_level",
        columns="mechanism",
        values=["mean_downtime", "safe_500"],
    )
    share, ded = (wide["mean_downtime", k] for k in ("Sharing", "Non-sharing"))
    a, b = (100 * wide["safe_500", k] for k in ("Sharing", "Non-sharing"))
    pd.DataFrame(
        dict(
            shared_mean=share,
            dedicated_mean=ded,
            reduction_percent=100 * (1 - share / ded),
            shared_confidence_percent=a,
            dedicated_confidence_percent=b,
            gain_pp=a - b,
        )
    ).to_csv(output / "sharing_main.csv")
    rows = []
    for name, group in summary.groupby("configuration_name"):
        k = int(group.vnf_count.iloc[0])
        primary = int(name.split("[")[1].split()[0])
        row = dict(
            vnfs=k,
            primaries_per_vnf=primary,
            minimum_tested=int(group.total_backup_level.min()),
            maximum_tested=int(group.total_backup_level.max()),
        )
        for mechanism, label in (("Sharing", "shared"), ("Non-sharing", "dedicated")):
            part = group[group.mechanism.eq(mechanism)]
            for limit, sla in [(1000, "90"), (500, "95")]:
                row[f"{label}_{sla}"] = part.loc[
                    part[f"safe_{limit}"] >= 0.95, "total_backup_level"
                ].min()
        rows.append(row)
    pd.DataFrame(rows).sort_values(["vnfs", "primaries_per_vnf"]).to_csv(
        output / "sharing_first_capacity.csv", index=False
    )
