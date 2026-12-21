"""Exact common-rate CTMC paths with nested backup pools and shared randomness.

Primary VMs and disjoint increments of a nested backup pool evolve as independent
birth--death chains. Their superposition gives exactly the required common-rate
VM process for every retained backup count. Observation at a 0.1 grid does not
limit the number of continuous-time events between observations.
"""

import numpy as np
from numba import njit, prange, set_num_threads


@njit(inline="always")
def uniform_open(state):
    """Advance SplitMix64 and return a uniform strictly inside (0, 1).

    Args:
        state: Unsigned 64-bit stream state.

    Returns:
        tuple: Updated state and a double with 52 random mantissa bits.
    """
    state = state + np.uint64(0x9E3779B97F4A7C15)
    value = state
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    value = value ^ (value >> np.uint64(31))
    return state, (float(value >> np.uint64(12)) + 0.5) * (1.0 / 4503599627370496.0)


@njit(parallel=True, cache=True)
def coupled_paths(primary, levels, failure_rate, repair_rate, horizon, step,
                  paths, seed, path_offset=0):
    """Generate grid and continuous downtime for several frozen backup levels.

    Args:
        primary: Number of primary VMs.
        levels: Strictly increasing positive integer backup counts.
        failure_rate: Individual exponential failure rate.
        repair_rate: Individual exponential repair rate.
        horizon: Service observation horizon.
        step: Observation grid spacing; horizon must be an integer multiple.
        paths: Number of independent paths in this block.
        seed: Unsigned 64-bit seed identifying the experiment and primary total.
        path_offset: First global path index, allowing reproducible block resume.

    Returns:
        tuple: Grid downtime counts (uint16), continuous downtime (float64),
            terminal failed-VM counts (int32), and event counts (int64).
            The first three arrays have shape (paths, number of levels).
    """
    count = len(levels)
    ticks = np.zeros((paths, count), dtype=np.uint16)
    continuous = np.zeros((paths, count), dtype=np.float64)
    terminal = np.zeros((paths, count), dtype=np.int32)
    events = np.zeros(paths, dtype=np.int64)
    max_tick = int(round(horizon / step))
    for path in prange(paths):
        sizes = np.empty(count + 1, dtype=np.int32)
        sizes[0] = primary
        for k in range(count):
            sizes[k + 1] = levels[k] - (levels[k - 1] if k else 0)
        faults = np.zeros(count + 1, dtype=np.int32)
        state = np.empty(count + 1, dtype=np.uint64)
        next_event = np.empty(count + 1, dtype=np.float64)
        path_key = seed ^ (np.uint64(path_offset + path + 1) * np.uint64(0xD2B74407B1CE6E93))
        for k in range(count + 1):
            state[k] = path_key ^ (np.uint64(k + 1) * np.uint64(0xCA5A826395121157))
            state[k], u = uniform_open(state[k])
            rate = failure_rate * sizes[k]
            next_event[k] = -np.log(u) / rate if rate > 0 else np.inf
        time = 0.0
        previous_tick = 0
        while time < horizon:
            component = 0
            for k in range(1, count + 1):
                if next_event[k] < next_event[component]:
                    component = k
            end = min(next_event[component], horizon)
            current_tick = min(int(np.floor(end / step)), max_tick)
            total_faults = faults[0]
            for k in range(count):
                total_faults += faults[k + 1]
                if total_faults > levels[k]:
                    continuous[path, k] += end - time
                    ticks[path, k] += current_tick - previous_tick
                terminal[path, k] = total_faults
            if end >= horizon:
                break
            time = end
            previous_tick = current_tick
            births = failure_rate * (sizes[component] - faults[component])
            deaths = repair_rate * faults[component]
            state[component], u = uniform_open(state[component])
            faults[component] += 1 if u * (births + deaths) < births else -1
            events[path] += 1
            rate = failure_rate * (sizes[component] - faults[component]) + repair_rate * faults[component]
            state[component], u = uniform_open(state[component])
            next_event[component] = time - np.log(u) / rate if rate > 0 else np.inf
    return ticks, continuous, terminal, events


def configure_threads(threads=16):
    """Limit JIT worker threads so the desktop retains CPU capacity.

    Args:
        threads: Requested number of Numba workers.
    """
    set_num_threads(threads)

