"""Rebuild the compact training histograms and holdout counts from the optional original archive."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/catalog"


def pack(archive, output):
    """Write the paper's row/interval histograms in the released representation."""
    metadata = json.loads((DATA / "metadata.json").read_bytes())
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["archive_sha256"]:
            raise ValueError("The supplied ordered archive differs from the paper's archive.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty destination for the rebuilt files.")
    archive_data = np.load(archive, mmap_mode="r", allow_pickle=False)
    begin, end = metadata["holdout"]
    if archive_data.shape != (metadata["rows"], end) or archive_data.dtype != np.int32:
        raise ValueError("Unexpected shape or tick representation.")
    boundaries = metadata["segment_boundaries"]
    holdout = np.empty(len(archive_data), dtype=np.int32)
    for shard in metadata["shards"]:
        offsets, tick_gaps, frequencies = [0], [], []
        for i in range(shard["start"], shard["stop"]):
            row = archive_data[i]
            if row.min() < 0 or row.max() > metadata["horizon_ticks"]:
                raise ValueError(f"Downtime outside the horizon in row {i}.")
            for start, stop in zip(boundaries, boundaries[1:]):
                frequency = np.bincount(row[start:stop])
                ticks = np.flatnonzero(frequency)
                if frequency.max() > np.iinfo(np.uint16).max:
                    raise OverflowError("Interval counts exceed the compact integer range.")
                frequencies.append(frequency[ticks].astype(np.uint16))
                tick_gaps.append(np.diff(ticks, prepend=0).astype(np.uint16))
                offsets.append(offsets[-1] + len(ticks))
            holdout[i] = (row[begin:end] >= metadata["unsafe_at_or_above_ticks"]).sum()
        rebuilt = dict(offsets=np.asarray(offsets, dtype=np.uint32),
                       tick_gaps=np.concatenate(tick_gaps), counts=np.concatenate(frequencies))
        with np.load(DATA / shard["file"], allow_pickle=False) as reference:
            for key, value in rebuilt.items():
                np.testing.assert_array_equal(value, reference[key])
        path = output / shard["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **rebuilt)
    np.testing.assert_array_equal(holdout, np.load(DATA / "holdout_counts.npy", allow_pickle=False))
    np.save(output / "holdout_counts.npy", holdout)
    print(f"Matched {len(metadata['shards'])} histogram files and {len(holdout)} holdout counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original ordered .npy matrix, stored locally.")
    parser.add_argument("--output", type=Path, required=True, help="An empty output directory.")
    args = parser.parse_args()
    pack(args.archive, args.output.resolve())

