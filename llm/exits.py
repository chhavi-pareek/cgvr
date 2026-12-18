"""A two-exit evacuation after Bode, Kemloh Wagoum and Codling (2015, R. Soc. Open Sci. 2:140410), for a comparison with
the human choices they recorded (round 22).

Their 464 participants each steered one pedestrian out of a room with two exits, top and bottom, whose corridors lead to
the same way out; the corridor behind the bottom exit is the shorter one. Computer pedestrians split about evenly between
the exits. Eight conditions crossed three treatments: S, a map shows which route is shorter; W, the top exit (on the longer
route) is 1.5 times as wide, so its queue clears faster; M, a message urges them to be the fastest. They recorded the exit
each participant used and whether they changed their mind (walked a fifth of the room towards one exit, then left by the
other).

Here every agent is one participant in their own copy of the room, as in the experiment: the computer pedestrians' queues
are scripted per episode and no agent sees another. A participant decides at the start and every 3 s while walking; once
at an exit they queue behind the pedestrians still there, walk their corridor and are replaced by a new participant in a
condition drawn at random. Context: S, W, M, the exit they are heading for, how the queues compare in length and in speed,
and how far across the room they are (1080 contexts). One step is one second.
"""
import numpy as np

S_WORDS = ("They cannot tell which of the two corridors is shorter.",
           "A map on the screen shows that the corridor behind the bottom exit is shorter than the one behind the top exit.")
W_WORDS = ("The two exits are the same width.", "The top exit is one and a half times as wide as the bottom exit.")
M_WORDS = ("They have been asked to leave the building.",
           "A message on the screen says: \"Attention, there has been an accident. Leave the building! Try to be the fastest.\"")
TARGET_WORDS = ("They have not chosen an exit yet.", "They are heading for the top exit.", "They are heading for the bottom exit.")
Q_WORDS = ("The queue at the top exit is much shorter than the queue at the bottom exit.",
           "The queue at the top exit is a little shorter than the queue at the bottom exit.",
           "The two queues are about the same length.",
           "The queue at the top exit is a little longer than the queue at the bottom exit.",
           "The queue at the top exit is much longer than the queue at the bottom exit.")
V_WORDS = ("The queue at the top exit is moving faster.", "The two queues are moving at about the same speed.",
           "The queue at the bottom exit is moving faster.")
ZONES = ("at their starting point in the middle of the room", "part of the way across the room",
         "close to the exit they are heading for")
ACTIONS = ("head for the top exit", "head for the bottom exit", "keep going the way they are going",
           "stop for a moment and watch the queues", "follow the people nearest to them", "go to whichever exit is nearer")
A_TOP, A_BOT, A_KEEP, A_WATCH, A_FOLLOW, A_NEAR = range(6)

SIZES = (2, 2, 2, 3, 5, 3, 3)              # S, W, M, target (none, top, bottom), queue length, queue speed, zone
N_CTX = int(np.prod(SIZES))
N_ACT = len(ACTIONS)
N_Z = len(ZONES)
WALK, DT = 9.0, 3                          # seconds from the start to either exit; seconds between decisions
Q0 = (14, 27)                              # computer pedestrians queued at each exit at the start, uniform
RATE, RATE_WIDE = 1.0, 1.5                 # people per second through an exit; the wide exit under W
CORRIDOR = (25, 15)                        # seconds along the corridor behind the top (long) and bottom (short) exit
Q_EDGES = (-6, -2, 2, 6)                   # top minus bottom queue, people
CHANGE = 2.0                               # seconds walked towards one exit before leaving by the other: a change of mind
NEVER = 10 ** 12


def ctx_index(*p):
    return np.ravel_multi_index(tuple(np.asarray(x) for x in p), SIZES)


def ctx_parts(c):
    return np.unravel_index(np.asarray(c), SIZES)


def prompt(c, rot=0):
    s, w, m, t, q, v, z = (int(x) for x in ctx_parts(c))
    opts = "\n".join(f"{'ABCDEF'[i]}) {ACTIONS[(i + rot) % N_ACT]}" for i in range(N_ACT))
    return ("You are simulating one person in a computer-game experiment about evacuations. They steer a pedestrian in a "
            "room with two exits, one at the top and one at the bottom; each exit leads through a corridor to the same way "
            "out of the building. Computer-controlled pedestrians are leaving through both exits.\n"
            f"{S_WORDS[s]}\n{W_WORDS[w]}\n{M_WORDS[m]}\n{TARGET_WORDS[t]}\n{Q_WORDS[q]}\n{V_WORDS[v]}\n"
            f"They are {ZONES[z]}.\nWhat do they do next?\n{opts}\nAnswer with a single letter.")


class Exits:
    """n participants, each in their own room. cond bits: S = 4, W = 2, M = 1."""
    REVISE = ("target", "y", "zone", "busy_until", "activity", "walked")

    def __init__(self, n, rng):
        self.n, self.rng = n, rng
        self.gen = np.zeros(n, np.int64)
        self.inside = np.ones(n, bool)
        self.cond = np.zeros(n, np.int64)
        self.target = np.zeros(n, np.int64)
        self.y = np.zeros(n)                   # position: the top exit at +WALK, the bottom at -WALK
        self.zone = np.zeros(n, np.int64)
        self.walked = np.zeros((n, 2))         # seconds walked towards the top and the bottom exit
        self.q0 = np.zeros((n, 2))
        self.t0 = np.zeros(n, np.int64)
        self.busy_until = np.zeros(n, np.int64)
        self.exit_at = np.full(n, NEVER, np.int64)
        self.activity = np.full(n, -1, np.int64)
        self.done = {k: np.zeros(8) for k in ("n", "short", "change", "time")}
        self.respawn(np.arange(n), 0, stagger=True)

    def respawn(self, idx, step, stagger=False):
        idx = np.atleast_1d(idx)
        if idx.size == 0:
            return
        r = self.rng
        self.gen[idx] += 1
        self.cond[idx] = r.integers(0, 8, idx.size)
        self.target[idx] = 0
        self.y[idx] = 0.0
        self.zone[idx] = 0
        self.walked[idx] = 0.0
        self.q0[idx] = r.integers(Q0[0], Q0[1], (idx.size, 2))
        self.busy_until[idx] = step + (r.integers(0, 30, idx.size) if stagger else 0)
        self.t0[idx] = self.busy_until[idx]
        self.exit_at[idx] = NEVER
        self.activity[idx] = -1

    def present(self):
        return self.n

    def _rates(self, idx):
        return np.stack([np.where(self.cond[idx] & 2, RATE_WIDE, RATE), np.full(idx.size, RATE)], 1)

    def _queues(self, idx, tau):
        return np.maximum(self.q0[idx] - self._rates(idx) * np.maximum(tau, 0)[:, None], 0)

    def context(self, step, idx=None, target=None, zone=None, at_step=None):
        idx = np.arange(self.n) if idx is None else np.atleast_1d(idx)
        s = np.full(idx.size, step) if at_step is None else np.broadcast_to(np.asarray(at_step), idx.shape)
        tau = s - self.t0[idx]
        now, before = self._queues(idx, tau), self._queues(idx, tau - DT)
        q = np.searchsorted(Q_EDGES, now[:, 0] - now[:, 1], side="right")
        moved = (before - now) @ np.array([1.0, -1.0])
        v = np.where(moved >= 0.5, 0, np.where(moved <= -0.5, 2, 1))
        c = self.cond[idx]
        t = self.target[idx] if target is None else np.asarray(target)
        z = self.zone[idx] if zone is None else np.asarray(zone)
        return ctx_index(c >> 2 & 1, c >> 1 & 1, c & 1, t, q, v, z)

    def next_state(self, idx):
        """(target, zone) at the next decision: a walk's end position is set when it starts."""
        idx = np.atleast_1d(idx)
        return self.target[idx].copy(), self.zone[idx].copy()

    def next_decision_step(self, step, idx):
        return self.busy_until[np.atleast_1d(idx)].copy()

    def _dist(self, i, e):
        return WALK - self.y[i] if e == 1 else WALK + self.y[i]

    def apply(self, idx, actions, step):
        r = self.rng
        for i, a in zip(np.atleast_1d(idx), np.atleast_1d(actions)):
            self.activity[i] = a
            t = int(self.target[i])
            if a == A_TOP:
                t = 1
            elif a == A_BOT:
                t = 2
            elif a == A_FOLLOW:                # towards the exit more of the computer pedestrians are still heading for
                qs = self._queues(np.array([i]), np.array([step - self.t0[i]]))[0]
                t = 1 if qs[0] > qs[1] else 2 if qs[1] > qs[0] else int(r.integers(1, 3))
            elif a == A_NEAR:
                t = 1 if self.y[i] > 0 else 2 if self.y[i] < 0 else (t or int(r.integers(1, 3)))
            if a == A_WATCH or t == 0:         # keep going with no exit chosen yet: they stay put
                self.busy_until[i] = step + DT
                continue
            self.target[i] = t
            dt = min(float(DT), self._dist(i, t))
            self.y[i] += dt if t == 1 else -dt
            self.walked[i, t - 1] += dt
            d = self._dist(i, t)
            self.zone[i] = 2 if d <= DT else 1
            self.busy_until[i] = step + max(1, int(np.ceil(dt)))

    def snap(self, i):
        return {k: getattr(self, k)[i].copy() for k in self.REVISE}

    def revisable(self, i, a, step):
        return self.activity[i] == a and self.busy_until[i] > step and self.exit_at[i] == NEVER

    def unapply(self, i, pre, post, a, step):
        """Undo apply() of action a for participant i (still doing it); fields changed since stay."""
        for k, v in pre.items():
            if np.array_equal(getattr(self, k)[i], post[k]):
                getattr(self, k)[i] = v

    def tick(self, step):
        """Arrivals at an exit join its queue; people at the end of their corridor are out and replaced."""
        arrive = np.flatnonzero((self.target > 0) & (self.exit_at == NEVER) & (self.busy_until <= step))
        for i in arrive:
            e = int(self.target[i])
            if self._dist(i, e) > 1e-9:
                continue
            qs = self._queues(np.array([i]), np.array([step - self.t0[i]]))[0]
            rate = self._rates(np.array([i]))[0]
            self.exit_at[i] = step + int(np.ceil(qs[e - 1] / rate[e - 1] + CORRIDOR[e - 1]))
            self.busy_until[i] = NEVER
        for i in np.flatnonzero(self.exit_at <= step):
            e, c = int(self.target[i]), int(self.cond[i])
            self.done["n"][c] += 1
            self.done["short"][c] += e == 2
            self.done["change"][c] += self.walked[i, 2 - e] >= CHANGE
            self.done["time"][c] += step - self.t0[i]
            self.respawn(i, step)

    def outcomes(self):
        """The share leaving by the shorter (bottom) route and the share who changed their mind, in percent, pooled over
        the conditions, the mean time to get out, and the counts per condition (cond = 4 S + 2 W + M)."""
        d, n = self.done, max(self.done["n"].sum(), 1)
        out = dict(short_pct=100 * d["short"].sum() / n, change_pct=100 * d["change"].sum() / n,
                   t_out=d["time"].sum() / n)
        for k in range(8):
            out.update({f"n_c{k}": d["n"][k], f"short_c{k}": d["short"][k], f"change_c{k}": d["change"][k]})
        return out


World = Exits

if __name__ == "__main__":  # self-check: indices round-trip; a crowd that always heads for the bottom exit gets out
    c = np.arange(N_CTX)
    assert (ctx_index(*ctx_parts(c)) == c).all()
    w = Exits(300, np.random.default_rng(0))
    for t in range(600):
        w.tick(t)
        dec = np.flatnonzero(w.busy_until <= t)
        assert (w.context(t, dec) < N_CTX).all()
        w.apply(dec, np.full(dec.size, A_BOT), t)
    o = w.outcomes()
    assert o["short_pct"] == 100 and o["change_pct"] == 0 and o["t_out"] > WALK, o
    print(N_CTX, "contexts;", {k: round(v, 1) for k, v in o.items() if not k[-1].isdigit()}, "\n" + prompt(ctx_index(1, 1, 1, 0, 2, 1, 0)))
