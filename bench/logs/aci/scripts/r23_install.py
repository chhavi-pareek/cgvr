"""Round 23: install Qwen2.5-32B-Instruct (AWQ, vLLM on an A100; gpu_colab.py big) as answer tables. Run from cgvr/:
   .venv/bin/python -I bench/logs/aci/scripts/r23_install.py bench/logs/ieee/r23/big_in
Checks that each table was built from today's prompts (first and last), that it is a distribution at every context, and
writes it where the runs read it. Its latency column is the laptop Qwen2.5-7B's for the same scenario, so --speed 1 gives
the 32B the 7B's budget; the 32B/7B ratio of single-call latency on the A100 (same server, both AWQ) sets the other speed."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from llm import airport_mem, museum_mem, policy, station_mem  # noqa: E402

X = sys.argv[1]
for name, scn in (("station", None), ("station_mem", station_mem), ("museum_mem", museum_mem), ("airport_mem", airport_mem)):
    z = np.load(os.path.join(X, f"qwen2.5_32b_{name}.npz"), allow_pickle=False)
    pf, n = (policy.prompt, policy.N_CTX) if scn is None else (scn.prompt, scn.N_CTX)
    assert str(z["first_prompt"]) == pf(0) and str(z["last_prompt"]) == pf(n - 1), name
    P = z["P"]
    assert P.shape == (n, policy.N_ACT) and np.allclose(P.sum(1), 1) and (P > 0).all(), name
    lat = np.load(policy.table_path("qwen2.5:7b", scn), allow_pickle=False)["latency"]
    out = policy.table_path("qwen2.5:32b", scn)
    np.savez(out, P=P, latency=lat, model="qwen2.5:32b", letter_mass=z["letter_mass"], source=f"vLLM AWQ, {z['hf']}")
    print(name, "->", os.path.basename(out))
big, small = (np.median(json.load(open(os.path.join(X, f)))["single_call_s"]) for f in ("qwen2.5_32b.json", "qwen2.5_7b-awq.json"))
print(f"A100 single call: 32B {1e3 * big:.1f} ms, 7B {1e3 * small:.1f} ms, ratio {big / small:.2f} -> --speed {small / big:.3f}")
