"""Regenerate both independent arms of the three published Java/CTMC cases."""

import shutil
import subprocess
import json
from pathlib import Path

import numpy as np
import pandas as pd


CASES = [
    ([100, 500], 9, [9, 10], 684199140761670946),
    (
        [100, 100, 100, 100, 100, 500, 500, 500, 500, 1000],
        34,
        [33, 34, 35, 36],
        4577714369728168897,
    ),
    (
        [500, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000],
        81,
        [80, 81, 82, 83, 84],
        8385327232996993039,
    ),
]


def run(output, generate):
    source = Path(__file__).parent / "java"
    javac, java = (shutil.which(cmd) for cmd in ("javac", "java"))
    if not javac or not java:
        raise RuntimeError(
            "Install a Java Development Kit (tested with JDK 17) and add javac and java to PATH."
        )
    folder = output / "java"
    classes = folder / "classes"
    classes.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            javac,
            "-encoding",
            "UTF-8",
            "-d",
            str(classes),
            *(str(p) for p in sorted(source.rglob("*.java"))),
        ],
        check=True,
    )
    checked = subprocess.run(
        [java, "-cp", str(classes), "OrderCheck"],
        check=True,
        text=True,
        capture_output=True,
    )
    order_check = dict(
        rules=["lowest index", "highest index", "random"],
        case=[100, 500],
        backups=9,
        observations_verified=int(checked.stdout.strip()),
        paths_per_rule=100,
        seed=9001,
    )
    (folder / "allocation_order.json").write_text(
        json.dumps(order_check, indent=2) + "\n", encoding="utf-8"
    )
    result = []
    for i, (sizes, level, coupled, seed) in enumerate(CASES):
        primary = sum(sizes)
        file = folder / f"java_{primary}_{level}.csv"
        subprocess.run(
            [
                java,
                "-cp",
                str(classes),
                "PathHistogram",
                "shared",
                ",".join(map(str, sizes)),
                str(level),
                "20000",
                str(2026101601 + i),
                "3000",
                "20",
                str(file),
            ],
            check=True,
        )
        j = pd.read_csv(file)
        jp = j.loc[j.ticks >= 500, "count"].sum() / j["count"].sum()
        if j["count"].sum() != 20000:
            raise ValueError("Incomplete Java simulation")
        spec = dict(
            kind="homogeneous",
            primary=primary,
            levels=coupled,
            seed=seed,
            failure_rate=1 / 3000,
            repair_rate=1 / 20,
        )
        counts = np.zeros(10001, dtype=np.int64)
        for offset in range(0, 50000, 2000):
            ticks = generate(spec, 2000, offset)[0][:, coupled.index(level)]
            counts += np.bincount(ticks, minlength=10001)
        nonzero = np.flatnonzero(counts)
        pd.DataFrame(dict(ticks=nonzero, count=counts[nonzero])).to_csv(
            folder / f"ctmc_{primary}_{level}.csv", index=False
        )
        cp = counts[500:].sum() / counts.sum()
        se = np.sqrt(jp * (1 - jp) / 20000 + cp * (1 - cp) / 50000)
        result.append(
            dict(
                primary=primary,
                backup=level,
                java_probability=jp,
                ctmc_probability=cp,
                difference_approx_95_lower=jp - cp - 1.96 * se,
                difference_approx_95_upper=jp - cp + 1.96 * se,
            )
        )
    pd.DataFrame(result).to_csv(output / "java_ctmc_fresh.csv", index=False)
