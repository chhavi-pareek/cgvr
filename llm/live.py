"""A live model server: real calls to the local LLM, one at a time, in place of llm.schedule.Server.

The same interface (submit / cancel / backlog / poll; calls, busy_s, lat, P, live, prio, dropped), so a Run can be driven
in real time -- one simulated second per wall second -- with replies landing when the model actually answers. The
model's thread picks each request as Server.poll does (smallest prio class first, skipped if `live` says nobody can use
it) while holding `lock`, which the driver also holds while the Run steps, so the two never interleave. The reply is the
model's live distribution; at temperature 0 it matches the table drift is measured against, and `mismatch` counts where
it did not (TV above 1e-3).
"""
import threading
import time
from collections import deque

import numpy as np

from .policy import MODEL, ask


class LiveServer:
    def __init__(self, P, latency, t0, model=MODEL, scn=None, lock=None):
        self.P = [P]
        self.lat = [np.asarray(latency)]          # expected latency: the scheduler's estimate
        self.t0 = t0                              # wall clock of step 0
        self.model, self.scn = model, scn
        self.lock = lock if lock is not None else threading.RLock()
        self.cv = threading.Condition(self.lock)
        self.q = deque()
        self.done = []
        self.calls = self.small_calls = 0
        self.busy_s = 0.0
        self.running_since = None
        self.spans = []                           # (start, end) of every call, seconds since t0
        self.live_lat = []
        self.mismatch = 0
        self.live = None
        self.prio = None
        self.rot_req = {}
        self.dropped = 0
        self.stopped = False
        threading.Thread(target=self._serve, daemon=True).start()

    def _next(self):
        """The request to serve now, as Server.poll picks it, or None if the queue empties; called holding the lock."""
        while self.q:
            if self.prio is not None and len(self.q) > 1:
                k = min(range(len(self.q)), key=lambda j: self.prio(self.q[j][0], self.q[j][3]))
                if k:
                    self.q.rotate(-k)
                    item = self.q.popleft()
                    self.q.rotate(k)
                    self.q.appendleft(item)
            agent, ctx, _, model = self.q.popleft()
            if self.live is not None and not self.live(agent, ctx, model, time.perf_counter() - self.t0):
                self.dropped += 1
                continue
            return agent, ctx
        return None

    def _serve(self):
        while True:
            with self.cv:
                nxt = None
                while nxt is None:
                    while not self.q and not self.stopped:
                        self.cv.wait()
                    if self.stopped:
                        return
                    nxt = self._next()
                agent, ctx = nxt
                self.running_since = time.perf_counter() - self.t0
            p, dt = ask(ctx) if self.scn is None else ask(ctx, self.model, scn=self.scn)
            with self.cv:
                end = time.perf_counter() - self.t0
                self.busy_s += dt
                self.live_lat.append(dt)
                self.spans.append((end - dt, end))
                self.running_since = None
                self.mismatch += int(0.5 * np.abs(p - self.P[0][ctx]).sum() > 1e-3)
                self.done.append((end, agent, ctx, p))

    def submit(self, agent, ctx, step, model=0, front=False):
        with self.cv:
            (self.q.appendleft if front else self.q.append)((int(agent), int(ctx), float(step), int(model)))
            self.calls += 1
            self.cv.notify()

    def cancel(self, agent):
        """Withdraw an agent's requests the model has not started; returns how many."""
        with self.cv:
            gone = [r for r in self.q if r[0] == agent]
            self.q = deque(r for r in self.q if r[0] != agent)
            self.calls -= len(gone)
            return len(gone)

    def backlog(self, step):
        mean = float(self.lat[0].mean())
        with self.cv:
            now = time.perf_counter() - self.t0
            run = max(self.running_since + mean - now, 0.0) if self.running_since is not None else 0.0
            return run + len(self.q) * mean

    def poll(self, step):
        """Replies that have arrived by now, as (agent, ctx, p, model, rotation)."""
        with self.cv:
            now = time.perf_counter() - self.t0
            out = [(a, c, p, 0, -1) for t, a, c, p in self.done if t <= now]
            self.done = [d for d in self.done if d[0] > now]
        return out

    def duty(self, a, b):
        """Share of [a, b) (seconds since t0) the model spent computing."""
        with self.cv:
            return sum(max(0.0, min(e, b) - max(s, a)) for s, e in self.spans) / max(b - a, 1e-9)

    def stop(self):
        with self.cv:
            self.stopped = True
            self.cv.notify()
