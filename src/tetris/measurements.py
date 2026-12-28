import resource
from contextlib import contextmanager
from time import perf_counter, process_time


def rss_bytes():
    with open('/proc/self/status') as status:
        for line in status:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('VmRSS is unavailable')


def peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


class Measurements:
    def __init__(self):
        self.values = {}

    @contextmanager
    def phase(self, name):
        rss_entry = rss_bytes()
        wall_start, cpu_start = perf_counter(), process_time()
        try:
            yield
        finally:
            self.values.update({
                f'{name}_wall_s': perf_counter() - wall_start,
                f'{name}_cpu_s': process_time() - cpu_start,
                f'{name}_rss_entry_bytes': rss_entry,
                f'{name}_rss_exit_bytes': rss_bytes(),
                f'{name}_peak_rss_cumulative_bytes': peak_rss_bytes()
            })

    def checkpoint(self, name, wall_seconds):
        self.values.update({
            f'{name}_wall_s': wall_seconds,
            f'{name}_rss_exit_bytes': rss_bytes(),
            f'{name}_peak_rss_cumulative_bytes': peak_rss_bytes()
        })
