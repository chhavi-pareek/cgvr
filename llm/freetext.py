"""The museum with memory, each visitor's memory given as a free-text thought in their own words (round 21): every memory
state has T = 32 first-person thoughts written by the four models (llm/freetext_gen.py, llm/freetext_thoughts.json), and
a visitor keeps one voice k from arrival (a hash of the place and the person, so the world's own random draws are
unchanged), thinking the k-th thought of whatever is on their mind. 165,888 contexts, 32 times the museum with memory:
situations seldom repeat, and a reply to one thought says nothing exact about another.
"""
import json
import os

import numpy as np

from . import museum_mem as base

_THOUGHTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "freetext_thoughts.json")))
THOUGHTS = tuple(tuple(_THOUGHTS[m]) for m in base.MEMORY)
T = len(THOUGHTS[0])
assert all(len(t) == T for t in THOUGHTS)

for _k, _v in vars(base).items():
    if not _k.startswith("__") and _k not in ("prompt", "ctx_parts", "ctx_index", "World", "SIZES", "N_CTX"):
        globals()[_k] = _v
SIZES = tuple(base.SIZES) + (T,)
N_CTX = base.N_CTX * T


def ctx_parts(c):
    c = np.asarray(c)
    return tuple(base.ctx_parts(c // T)) + (c % T,)


def ctx_index(*p):
    return np.asarray(base.ctx_index(*p[:-1])) * T + np.asarray(p[-1])


def prompt(c, rot=0):
    b, k = divmod(int(c), T)
    m = int(base.ctx_parts(b)[-1])
    return base.prompt(b, rot).replace(f"\n{base.MEMORY[m]}\n", f"\nThey think: \"{THOUGHTS[m][k]}\"\n", 1)


class World(base.World):
    """The museum with memory; each visitor thinks in the voice of their place and generation."""

    def voice(self, idx):
        return (idx * 7919 + self.gen[idx] * 104729) % T

    def context(self, step, idx=None, *a, **kw):
        ii = np.arange(self.n) if idx is None else np.atleast_1d(idx)
        return np.asarray(base.World.context(self, step, idx, *a, **kw)) * T + self.voice(ii)


if __name__ == "__main__":  # self-check: every prompt carries its thought in place of the memory line
    for c in np.random.default_rng(0).integers(0, N_CTX, 200):
        b, k = divmod(int(c), T)
        m = int(base.ctx_parts(b)[-1])
        assert THOUGHTS[m][k] in prompt(c) and base.MEMORY[m] not in prompt(c), c
        assert int(ctx_index(*ctx_parts(c))) == c
    print(N_CTX, "contexts;", prompt(N_CTX - 1))
