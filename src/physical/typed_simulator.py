"""Exact physical-type CTMC with baseline-rate shared backup VMs."""

from .homogeneous_simulator import np, njit, prange, uniform_open


@njit(parallel=True, cache=True)
def typed_paths(primaries, levels, failure_rates, repair_rates, backup_failure,
                backup_repair, horizon, step, paths, seed, path_offset=0):
    """Generate shared physical paths without changing a VM's type on allocation.

    Args:
        primaries: Primary population of each VNF type.
        levels: Increasing positive backup levels sharing nested physical pools.
        failure_rates: Per-VM failure rates for the primary types.
        repair_rates: Per-VM repair rates for the primary types.
        backup_failure: Physical backup failure rate, including allocated backups.
        backup_repair: Physical backup repair rate, including allocated backups.
        horizon: Observation duration.
        step: Reporting grid spacing.
        paths: Fixed number of independent simulated paths.
        seed: Reproducible unsigned stream seed.
        path_offset: Index of the first path in a resumed block.

    Returns:
        tuple: Grid ticks, continuous downtime, terminal total failures and events.

    Notes:
        Under complete compatibility and instantaneous work-conserving allocation,
        some VNF is down exactly when total failed physical VMs exceeds backups.
        FIFO chooses which VNF is short; it cannot change this SFC-down indicator.
        Independent physical type chains therefore suffice for the requested SFC
        metric. Backups retain baseline rates when allocated to a different VNF.
    """
    count, types = len(levels), len(primaries)
    components = types+count
    ticks = np.zeros((paths, count), dtype=np.uint16)
    continuous = np.zeros((paths, count), dtype=np.float64)
    terminal = np.zeros((paths, count), dtype=np.int32)
    events = np.zeros(paths, dtype=np.int64)
    max_tick = int(round(horizon/step))
    for path in prange(paths):
        sizes = np.empty(components, dtype=np.int32)
        lambdas, mus = np.empty(components), np.empty(components)
        for k in range(types):
            sizes[k], lambdas[k], mus[k] = primaries[k], failure_rates[k], repair_rates[k]
        for k in range(count):
            sizes[types+k] = levels[k]-(levels[k-1] if k else 0)
            lambdas[types+k], mus[types+k] = backup_failure, backup_repair
        faults = np.zeros(components, dtype=np.int32)
        state = np.empty(components, dtype=np.uint64)
        next_event = np.empty(components)
        path_key = seed ^ (np.uint64(path_offset+path+1)*np.uint64(0xD2B74407B1CE6E93))
        for k in range(components):
            state[k] = path_key ^ (np.uint64(k+1)*np.uint64(0xCA5A826395121157))
            state[k], u = uniform_open(state[k])
            rate = lambdas[k]*sizes[k]
            next_event[k] = -np.log(u)/rate if rate > 0 else np.inf
        time, previous_tick = 0., 0
        while time < horizon:
            component = 0
            for k in range(1, components):
                if next_event[k] < next_event[component]:
                    component = k
            end = min(next_event[component], horizon)
            current_tick = min(int(np.floor(end/step)), max_tick)
            total_faults = 0
            for k in range(types):
                total_faults += faults[k]
            for k in range(count):
                total_faults += faults[types+k]
                if total_faults > levels[k]:
                    continuous[path, k] += end-time
                    ticks[path, k] += current_tick-previous_tick
                terminal[path, k] = total_faults
            if end >= horizon:
                break
            time, previous_tick = end, current_tick
            births = lambdas[component]*(sizes[component]-faults[component])
            deaths = mus[component]*faults[component]
            state[component], u = uniform_open(state[component])
            faults[component] += 1 if u*(births+deaths) < births else -1
            events[path] += 1
            rate = lambdas[component]*(sizes[component]-faults[component])+mus[component]*faults[component]
            state[component], u = uniform_open(state[component])
            next_event[component] = time-np.log(u)/rate if rate > 0 else np.inf
    return ticks, continuous, terminal, events
