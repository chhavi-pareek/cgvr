"""Round 14 follow-up (diagnostic, no prediction): is the one mismatch per set in live_check.py the repeated prompt? Ask 6 fresh
contexts twice in a row each (Llama museum, largest mismatch) and compare both calls with the table."""
import numpy as np
from llm import museum_mem
from llm.policy import ask, build_table
P, _ = build_table("llama3.1:8b", scn=museum_mem)
cs = np.random.default_rng(11).choice(museum_mem.N_CTX, 6, replace=False)
ask(0, "llama3.1:8b", scn=museum_mem)
for c in cs:
    a, _ = ask(int(c), "llama3.1:8b", scn=museum_mem)
    b, _ = ask(int(c), "llama3.1:8b", scn=museum_mem)
    print(int(c), f"first call TV {0.5 * np.abs(a - P[c]).sum():.2e}, repeated call TV {0.5 * np.abs(b - P[c]).sum():.2e}", flush=True)
