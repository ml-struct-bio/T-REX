"""Allocated CPU execution capacity, independent of the GPU worker pool."""
import os


def is_cpu(slot):
    # Persisted in DispatchRecord, including recovery and detached finished slots.
    return getattr(slot, 'gpu_id', None) == 'cpu'


def gpu_slots(slots):
    return [slot for slot in slots if not is_cpu(slot)]


def native_cpu_threads():
    """Physical capacity for native CPU work, not a scientific/output quota.

    Operators can reserve a specific CPU share. Otherwise use the allocated
    cores, so a valid small allocation can run the configured native method.
    """
    allocated = int(os.environ.get('SLURM_CPUS_PER_TASK', len(os.sched_getaffinity(0))))
    threads = int(os.environ.get('TREX_NATIVE_CPU_THREADS', allocated))
    if not 1 <= threads <= allocated:
        raise ValueError('TREX_NATIVE_CPU_THREADS must fit the allocated CPU threads')
    return threads


def make_slots(start, *, enabled, required_threads=1):
    from ..campaign.runtime.worker import WorkerSlot
    if not enabled:
        return []
    capacity = native_cpu_threads()
    if capacity < required_threads:
        raise ValueError(f'Native CPU capacity {capacity} is below the configured '
                         f'Proton request of {required_threads} threads; increase '
                         'TREX_NATIVE_CPU_THREADS or the Slurm CPU allocation')
    return [WorkerSlot(start+i, 'cpu') for i in range(capacity)]
