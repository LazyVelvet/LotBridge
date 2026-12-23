# -*- coding: utf-8 -*-

import time
from collections import defaultdict
from contextlib import contextmanager


class _Profiler:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.t0 = 0.0
        self.sections = defaultdict(lambda: [0.0, 0])
        self.counts = defaultdict(int)
        self.notes = []

    def start(self):
        self.reset()
        self.active = True
        self.t0 = time.perf_counter()

    def stop(self) -> float:
        dt = time.perf_counter() - self.t0 if self.active else 0.0
        self.active = False
        return dt

    @contextmanager
    def section(self, name: str):
        if not self.active:
            yield
            return
        t = time.perf_counter()
        try:
            yield
        finally:
            rec = self.sections[name]
            rec[0] += time.perf_counter() - t
            rec[1] += 1

    def count(self, name: str, n: int = 1):
        if self.active:
            self.counts[name] += n

    def add(self, name: str, dt: float):
        if self.active:
            rec = self.sections[name]
            rec[0] += dt
            rec[1] += 1

    def format_report(self, total_s: float) -> str:
        lines = [f"[Sims4] === Import profile: {total_s:.2f} s ==="]
        for name, (dt, n) in sorted(self.sections.items(), key=lambda kv: -kv[1][0]):
            if dt >= 0.001:
                avg = (dt / n * 1000.0) if n else 0.0
                lines.append(f"  {dt:6.2f} s ({n:4d}×, {avg:5.1f} ms)  {name}")
        if self.counts:
            lines.append("  Counters:")
            for name, val in sorted(self.counts.items()):
                lines.append(f"    {name}: {val}")
        return "\n".join(lines)


_P = _Profiler()
start = _P.start
stop = _P.stop
section = _P.section
count = _P.count
add = _P.add
format_report = _P.format_report
