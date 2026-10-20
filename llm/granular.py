"""A scenario with finer prompts (reviewer check, round 13): every context gains one factor with K values that the
model ignores, as a detail of a richer prompt might be. Each person draws a value on arrival, from a hash of the place
and the person, so the world's random draws, and with them the reference crowd, are exactly the base scenario's; the
answer table is the base table repeated K times. A scheduler sees K times as many contexts, so the reply cache and
revision, which need a context to recur, are tested where it recurs K times less often. The charge-prediction kernel
factorizes over the base context and the new factor; llm/schedule.py uses that (`G`) instead of a dense kernel.
"""
import numpy as np


def granular(base, K):
    """The scenario module `base` with the extra factor; the result has the attributes the scheduler reads."""

    class World(base.World):
        def tag(self, idx):
            return (idx * 7919 + self.gen[idx] * 104729) % K

        def context(self, step, idx=None, *a, **kw):
            ii = np.arange(self.n) if idx is None else np.atleast_1d(idx)
            return np.asarray(base.World.context(self, step, idx, *a, **kw)) * K + self.tag(ii)

    class Scenario:
        pass

    s = Scenario()
    s.__dict__.update({k: v for k, v in vars(base).items() if not k.startswith("__")})
    s.World, s.G, s.base = World, K, base
    s.SIZES = tuple(base.SIZES) + (K,)
    s.N_CTX = base.N_CTX * K
    s.ctx_parts = lambda c: tuple(base.ctx_parts(np.asarray(c) // K)) + (np.asarray(c) % K,)
    s.ctx_index = lambda *p: np.asarray(base.ctx_index(*p[:-1])) * K + np.asarray(p[-1])
    return s


def table(P, K):
    """The answer table of granular(base, K) from the base table: context c*K + e answers as c."""
    return np.repeat(P, K, axis=0)
