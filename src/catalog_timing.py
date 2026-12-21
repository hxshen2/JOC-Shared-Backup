"""Measure compact-catalog preparation or replay the archived sample-input workload."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

if __package__:
    from .catalog import DATA, NESTED_SIZES, ROOT, SLA_TICKS, parameters, statistics
else:
    from catalog import DATA, NESTED_SIZES, ROOT, SLA_TICKS, parameters, statistics


def benchmark(archive_path, output):
    """Measure the published nested training prefixes under one input representation.

    Args:
        archive_path: Optional original 4,788 by 200,000 int32 NumPy archive. When
            omitted, measure decoding and processing the publicly shipped histograms.
        output: CSV path recording measured wall time and input representation.

    Returns:
        One measurement per sample size. The archive measurement covers a full pass
        copying, sorting, computing and checking the paper's DRO, CVaR and SAA statistics. The
        compact measurement covers decoding, merging and computing catalog statistics.
        Neither time includes simulation or planning. OS caches are not flushed.
    """
    archive = None
    if archive_path is not None:
        with Path(archive_path).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))[
            "archive_sha256"
        ]
        if actual != expected:
            raise ValueError(
                "Original data do not match the published archive fingerprint."
            )
        archive = np.load(archive_path, mmap_mode="r", allow_pickle=False)
    measurements = []
    for n in NESTED_SIZES:
        m, _, coefficient = parameters(n, 0.05)
        statistics.cache_clear()
        if archive is None:
            start = perf_counter()
            stats = statistics(n)
            elapsed = perf_counter() - start
            rows = len(stats)
            representation = "compact_histogram"
        else:
            # Prepare the independent reference before timing; the published
            # workload includes a per-setting comparison inside the timed pass.
            expected_values = statistics(n)[
                ["q_numerator", "critical_numerator", "tail_ticks", "unsafe_count"]
            ]
            start = perf_counter()
            for row_id, source in enumerate(archive):
                values = np.array(source[:n], copy=True)
                ordered = np.sort(values)[::-1]
                tail = ordered[:m]
                distance = np.maximum(SLA_TICKS - tail, 0).astype(np.int64)
                computed = (
                    coefficient * int(distance[-1]) + 1,
                    distance.sum(),
                    tail.sum(dtype=np.int64),
                    np.count_nonzero(values >= SLA_TICKS),
                )
                if tuple(expected_values.iloc[row_id]) != computed:
                    raise ValueError(f"Ordered and compact inputs differ for n={n}, row={row_id}.")
            elapsed = perf_counter() - start
            rows = len(expected_values)
            representation = "original_ordered_archive"
        measurements.append(
            dict(
                n=n,
                physical_rows=rows,
                input_representation=representation,
                preparation_seconds=elapsed,
            )
        )
    result = pd.DataFrame(measurements)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Optional complete local historical NumPy archive."
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    name = "original_input_timing.csv" if args.archive else "compact_input_timing.csv"
    print(
        benchmark(
            args.archive, args.output or ROOT / "outputs/calibration" / name
        ).to_string(index=False)
    )
