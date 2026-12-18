"""Round 21: install the free-text museum's bf16 tables from the A100 (gpu_colab.py freetext) as answer tables. Run from cgvr/:
   .venv/bin/python bench/logs/aci/scripts/r21_install.py bench/logs/ieee/r21/gpu
Checks that each table was built from today's prompts (first and last prompt), that it is a distribution at every context,
and writes it where the runs read it. Its latency column is the museum with memory's, repeated (the runs draw service
times from the station table, so it is never used)."""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from llm import freetext, museum_mem, policy  # noqa: E402

for f in sorted(glob.glob(os.path.join(sys.argv[1], "*_museum_freetext_bf16.npz"))):
    z = np.load(f)
    model = str(z["model"])
    assert str(z["first_prompt"]) == freetext.prompt(0) and str(z["last_prompt"]) == freetext.prompt(freetext.N_CTX - 1), f
    P = z["P"]
    assert P.shape == (freetext.N_CTX, policy.N_ACT) and np.allclose(P.sum(1), 1) and (P > 0).all(), f
    lat = np.repeat(np.load(policy.table_path(model, museum_mem))["latency"], freetext.T)
    out = policy.table_path(model, freetext)
    np.savez(out, P=P, latency=lat, model=model, letter_mass=z["letter_mass"], source=f"vLLM bf16, {z['hf']}")
    print(model, "->", os.path.basename(out), f"letter mass median {np.median(z['letter_mass']):.3f}, {float(z['seconds']):.0f} s on the GPU")
