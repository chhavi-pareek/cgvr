"""Round 26, sampling error of the hosted models' route gaps (descriptive, not predicted): redraw each context's
recorded answers with replacement within its rotation, rebuild the table, rerun the same 30 crowds. No API call.
  .venv/bin/python bench/logs/aci/scripts/r26_boot.py [models]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r26_gemini as g  # noqa: E402

R = 10
for model in sys.argv[1:] or list(g.MODELS):
    s = g.state(model)
    gaps = []
    for b in range(R):
        rng = np.random.default_rng([26, b])
        all7 = np.concatenate([s["counts"], s["other"][:, :, None]], 2)          # a non-letter is an outcome too
        n = all7.sum(2)
        new = rng.multinomial(n, all7 / np.maximum(n, 1)[:, :, None] + (n == 0)[:, :, None] / 7)
        assert (new.sum(2) == n).all()
        _, p, _, _ = g.crowd(g.table(dict(s, counts=new[:, :, :6], other=new[:, :, 6])))
        gaps.append(np.abs(p - g.r22.HP).mean())
    print(f"{model}: route gap over {R} redraws {np.mean(gaps):.3f}, {min(gaps):.3f}-{max(gaps):.3f}", flush=True)
