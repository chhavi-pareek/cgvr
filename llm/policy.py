"""The expensive tier (a local LLM, via Ollama) and the cheap ones (surrogates).

LLM policy: the person's situation is written into a prompt with the six actions as lettered
options, and the model's log-probabilities for the first answer token give its EXACT action
distribution -- one forward pass, no sampling noise. Temperature 0, so the same prompt always
gives the same distribution.

Ground truth: `build_table` asks the model about every one of the 576 contexts once and caches
the answers. That table is a MEASURING device -- it is how the benchmark knows what the LLM
would have said at a decision the scheduler served with a surrogate. The scheduler itself never
reads it; everything it knows about the LLM comes from calls it paid for.

Surrogates (cost microseconds, not a model call):
  Marginal   the average of the replies seen so far, per persona
  Distilled  an additive log-linear model -- one weight per (feature value, action), 19 x 6 --
             fitted to the soft labels of every reply received. It cannot memorise the 576-way
             table (it has no interaction terms), so what it gets right it gets by generalising.
"""
import hashlib
import json
import math
import os
import time
import urllib.request

import numpy as np

from . import station
from .station import (ACTIONS, N_ACT, N_CTX, N_K, N_P, N_Q, N_T, N_Z, PERSONAS, Q_WORDS, T_WORDS, ZONES,
                      ctx_parts)

LETTERS = "ABCDEF"
MODEL = "qwen2.5:7b"
URL = "http://localhost:11434/api/chat"
FLOOR = 1e-4          # probability given to an option outside the model's top-20 tokens
# the tabulated answers are the ground truth every LLM result is measured against, so they are
# versioned with the code (llm/tables/), not with the gitignored logs
TABLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")


def prompt(c, rot=0):
    """rot: the options shown rotated, letter j naming action (j + rot) % 6 (rot 0: the original)."""
    p, t, k, q, z = (int(v) for v in ctx_parts(c))
    opts = "\n".join(f"{LETTERS[i]}) {ACTIONS[(i + rot) % N_ACT]}" for i in range(N_ACT))
    return (f"You are simulating one person in a busy train station. Decide what they do next.\n"
            f"Person: {PERSONAS[p]}.\n"
            f"Their train leaves in {T_WORDS[t]}.\n"
            f"They {'already have' if k else 'do not have'} a ticket.\n"
            f"The ticket queue is {Q_WORDS[q]}.\n"
            f"They are at {ZONES[z]}.\n"
            f"What do they do next?\n{opts}\nAnswer with a single letter.")


def ask(c, model=MODEL, timeout=120, scn=None, rot=0, mass=False):
    """(distribution over the six actions, seconds taken) for context c, the options shown rotated
    by rot; the distribution is returned over the actions in their original order. It is the first
    token restricted to the six letters, i.e. the model under single-letter constrained decoding;
    mass=True also returns the probability the unconstrained model put on the letters."""
    text = prompt(c, rot) if scn is None else scn.prompt(c, rot)
    body = {"model": model, "messages": [{"role": "user", "content": text}], "stream": False,
            "options": {"temperature": 0, "num_predict": 1}, "logprobs": True, "top_logprobs": 20}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    out = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    dt = time.perf_counter() - t0
    p, on = letter_dist(((t["token"], t["logprob"]) for t in out["logprobs"][0]["top_logprobs"]), rot)
    return (p, dt, on) if mass else (p, dt)


def letter_dist(top, rot=0):
    """(the six-action distribution, the letters' total probability) from the first token's top
    (token, logprob) pairs, the options shown rotated by rot."""
    p = np.full(N_ACT, FLOOR)
    for tok, lp in top:
        s = tok.strip()
        if len(s) == 1 and s in LETTERS:
            j = (LETTERS.index(s) + rot) % N_ACT
            p[j] = max(p[j], math.exp(lp))
    return p / p.sum(), float(np.where(p > FLOOR, p, 0).sum())


def table_path(model=MODEL, scn=None, rot=0):
    pr, n = (prompt, N_CTX) if scn is None else (scn.prompt, scn.N_CTX)
    h = hashlib.sha1((model + pr(0, rot) + pr(n - 1, rot)).encode()).hexdigest()[:10]
    return os.path.join(TABLES, f"llm_table_{model.replace(':', '_')}_{h}.npz")


def build_table(model=MODEL, force=False, log=print, scn=None, rot=0):
    """The LLM's exact distribution at every context, plus the latency of every call. scn: a
    scenario module (llm/museum.py); the station by default. rot: the options shown rotated."""
    path = table_path(model, scn, rot)
    n_ctx = N_CTX if scn is None else scn.N_CTX
    if os.path.exists(path) and not force:
        t = np.load(path)
        return t["P"], t["latency"]
    ask(0, model, scn=scn, rot=rot)                 # load the model before timing anything
    P = np.empty((n_ctx, N_ACT))
    lat = np.empty(n_ctx)
    on = np.empty(n_ctx)
    os.makedirs(TABLES, exist_ok=True)
    part, start = path[:-4] + "_part.npz", 0       # long tables resume where they stopped
    if os.path.exists(part) and not force:
        t = np.load(part)
        start = int(t["done"])
        P[:start], lat[:start], on[:start] = t["P"][:start], t["latency"][:start], t["letter_mass"][:start]
    for c in range(start, n_ctx):
        P[c], lat[c], on[c] = ask(c, model, scn=scn, rot=rot, mass=True)
        if log and c % 96 == 95:
            log(f"  {c + 1}/{n_ctx} contexts, median call {np.median(lat[:c + 1]) * 1e3:.0f} ms")
        if c % 480 == 479:
            np.savez(part, P=P, latency=lat, letter_mass=on, done=c + 1)
    np.savez(path, P=P, latency=lat, model=model, letter_mass=on)
    if os.path.exists(part):
        os.remove(part)
    return P, lat


def build_rotations(model=MODEL, scn=None, log=print):
    """The answers under all six rotations of the options, (6, contexts, actions), and the latency
    of every call. Asking with the options in a uniformly random order makes the model's decision a
    draw from their mean: that mixture is the order-free reference, and one call still decides."""
    tabs = [build_table(model, scn=scn, rot=r, log=log) for r in range(N_ACT)]
    return np.stack([t[0] for t in tabs]), np.concatenate([t[1] for t in tabs])


def kl(q, p):
    """Per-row KL(q || p) in nats."""
    q, p = np.atleast_2d(q), np.atleast_2d(p)
    return (q * (np.log(q) - np.log(p))).sum(-1)


# -- surrogates ---------------------------------------------------------------------------

def features(c, scn=station):
    """One-hot of each context factor separately (station: 6 + 4 + 2 + 3 + 4 = 19 columns), no
    interactions."""
    parts = scn.ctx_parts(np.atleast_1d(c))
    cols = []
    for v, n in zip(parts, scn.SIZES):
        cols.append(np.eye(n)[v])
    return np.hstack(cols)


def features_pairs(c, scn=station):
    """features() plus a one-hot of every pair of context factors (reviewer check, round 12)."""
    parts, sizes = scn.ctx_parts(np.atleast_1d(c)), scn.SIZES
    cols = [features(c, scn)]
    for i in range(len(sizes)):
        for j in range(i + 1, len(sizes)):
            cols.append(np.eye(sizes[i] * sizes[j])[parts[i] * sizes[j] + parts[j]])
    return np.hstack(cols)


class Marginal:
    """The average reply per persona (the global average before a persona has been seen). Like
    Distilled it changes only when fitted: the ledger's exact charges are computed for the
    surrogate in use and recomputed after every fit, so a surrogate that moved with each reply
    would make them stale (it did: true drift reached 1.1x the cap)."""

    def __init__(self, scn=station):
        self.scn = scn
        self.sum = np.zeros((scn.SIZES[0], N_ACT))
        self.cnt = np.zeros(scn.SIZES[0])
        self.new_sum, self.new_cnt = self.sum.copy(), self.cnt.copy()

    def observe(self, c, p):
        per = self.scn.ctx_parts(np.atleast_1d(c))[0]
        np.add.at(self.new_sum, per, np.atleast_2d(p))
        np.add.at(self.new_cnt, per, 1)

    def fit(self):
        self.sum, self.cnt = self.new_sum.copy(), self.new_cnt.copy()

    def __call__(self, c):
        per = self.scn.ctx_parts(np.atleast_1d(c))[0]
        glob = self.sum.sum(0) + 1e-9
        q = np.where(self.cnt[per, None] > 0, self.sum[per] / np.maximum(self.cnt[per, None], 1), glob / glob.sum())
        q = np.maximum(q, FLOOR)
        return q / q.sum(-1, keepdims=True)


class Distilled:
    """Additive log-linear model fitted to every reply's soft label (minimises KL(p || q))."""
    feat = staticmethod(features)

    def __init__(self, l2=1e-3, scn=station):
        self.scn = scn
        self.W = np.zeros((sum(scn.SIZES), N_ACT))
        self.b = np.zeros(N_ACT)
        self.X, self.Y = [], []
        self.l2 = l2

    def observe(self, c, p):
        self.X.append(self.feat(c, self.scn))
        self.Y.append(np.atleast_2d(p))

    def fit(self, iters=200, lr=0.5):
        if not self.X:
            return
        X, Y = np.vstack(self.X), np.vstack(self.Y)
        for _ in range(iters):
            z = X @ self.W + self.b
            z -= z.max(1, keepdims=True)
            q = np.exp(z)
            q /= q.sum(1, keepdims=True)
            g = (q - Y) / len(X)
            self.W -= lr * (X.T @ g + self.l2 * self.W)
            self.b -= lr * g.sum(0)

    def __call__(self, c):
        z = self.feat(c, self.scn) @ self.W + self.b
        z -= z.max(1, keepdims=True)
        q = np.exp(z)
        q = np.maximum(q / q.sum(1, keepdims=True), FLOOR)
        return q / q.sum(1, keepdims=True)


class Pairwise(Distilled):
    """Distilled with every pairwise interaction of the context factors too (reviewer check, round 12). The step is
    scaled by the ratio of active features, additive over pairwise, so that gradient descent stays stable."""
    feat = staticmethod(features_pairs)

    def __init__(self, l2=1e-3, scn=station):
        super().__init__(l2, scn)
        k = len(scn.SIZES)
        self.W = np.zeros((features_pairs(0, scn).shape[1], N_ACT))
        self.step = k / (k + k * (k - 1) / 2)

    def fit(self, iters=200, lr=0.5):
        super().fit(iters, lr * self.step)
