"""Round 22: install the two-exit room's bf16 tables from the A100 (gpu_colab.py exits), one per rotation. Run from cgvr/:
   .venv/bin/python bench/logs/aci/scripts/r22_install.py bench/logs/ieee/r22/gpu
Checks each table against today's prompts and writes it where build_table and build_rotations read it. The latency column
is the station table's median for the model (runs draw service times from the station table, so it is never used)."""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from llm import exits, policy  # noqa: E402

for f in sorted(glob.glob(os.path.join(sys.argv[1], "*_exits_rot*_bf16.npz"))):
    z = np.load(f)
    model, rot = str(z["model"]), int(z["rot"])
    assert str(z["first_prompt"]) == exits.prompt(0, rot) and str(z["last_prompt"]) == exits.prompt(exits.N_CTX - 1, rot), f
    P = z["P"]
    assert P.shape == (exits.N_CTX, policy.N_ACT) and np.allclose(P.sum(1), 1) and (P > 0).all(), f
    lat = np.full(exits.N_CTX, np.median(np.load(policy.table_path(model))["latency"]))
    out = policy.table_path(model, exits, rot)
    np.savez(out, P=P, latency=lat, model=model, letter_mass=z["letter_mass"], source=f"vLLM bf16, {z['hf']}")
    print(model, "rot", rot, "->", os.path.basename(out), f"letter mass median {np.median(z['letter_mass']):.3f}")
