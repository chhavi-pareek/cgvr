"""Round 27 predictions T0-T4 (STATE.md), coded and committed before the runs. Run from cgvr/:
   .venv/bin/python bench/logs/aci/scripts/r27_rules.py
PARITY's parameters with prefetch and revision, seeds 360-389. Part A: the cap at 5, 10 and 20 nats in all 24 settings,
PARITY and the six rivals with revision, time over the cap measured at the same cap. Part B: nine one-at-a-time variants
of PARITY in the Gemma museum, N 1000/2000, against the rivals of Part A at 10 nats on the same seeds.
Paired two-sided Wilcoxon over seeds, Holm over the settings of each prediction, p < 0.01. "Best" is the rival with the
lowest mean of that metric in that setting, chosen on the same seeds, which favours the rivals. The cap binds where the best
rival is over it >= 0.05% of agent-time. R27_DIR and R27_SEEDS override the folder and seeds (dry runs only)."""
import csv
import os

import numpy as np
from scipy import stats

D = os.environ.get("R27_DIR", "bench/logs/ieee/r27")
SEEDS = [int(s) for s in os.environ.get("R27_SEEDS", " ".join(map(str, range(360, 390)))).split()]
SCN = ("station_mem", "museum_mem", "airport_mem")
MODEL = ("qwen2.5", "gemma2", "llama3.1", "mistral")
SIZES = (1000, 2000)
CAPS = (5, 10, 20)
RIVALS = ("cascade/reh 0.2", "cascade", "view_lod", "round_robin", "cascade/rev-aware", "cascade/rev-aware reh 0.2")
CREV, PARITY = "cascade/rev-aware", "parity/risk strict reh wait 30"
VARIANTS = {"A0.1": PARITY, "A0.4": PARITY, "X0.25": PARITY, "rho0": "parity/risk strict wait 30", "rho0.4": PARITY,
            "W15": "parity/risk strict reh wait 15", "W60": "parity/risk strict reh wait 60", "tau0.25": PARITY, "tau1": PARITY}
DRIFT, OVER, HELD, FORCED = "kl_per_agent_h", "over_cap_frac", "stall_per_agent_h", "forced_per_agent_h"


def load(path, conds):
    if not os.path.exists(path):
        return None
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(r["condition"], {})[int(float(r["seed"]))] = r
    for c in conds:
        assert sorted(out.get(c, {})) == SEEDS, (path, c, "seeds")
    return lambda c, k: np.array([float(out[c][s][k]) for s in SEEDS])


def holm(ps):
    out, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def best(f, k):
    return min(RIVALS, key=lambda c: f(c, k).mean())


def test(name, pairs, need=None, above=0):
    """pairs: [(label, x, rival name, rival)]. Holds if x is significantly lower in >= need and higher in <= above."""
    if not pairs:
        print(f"{name}: no settings")
        return
    ps = holm([1.0 if np.allclose(x, y) else stats.wilcoxon(x, y).pvalue for _, x, _, y in pairs])
    lo = sum(p < 0.01 and x.mean() < y.mean() for p, (_, x, _, y) in zip(ps, pairs))
    hi = [k for p, (k, x, _, y) in zip(ps, pairs) if p < 0.01 and x.mean() > y.mean()]
    ratio = np.array([x.mean() / y.mean() for _, x, _, y in pairs if y.mean() > 0])
    rs = f"; median ratio {np.median(ratio):.2f} ({ratio.min():.2f}-{ratio.max():.2f})" if len(ratio) else ""
    verdict = "reported only" if need is None else "HOLDS" if lo >= need and len(hi) <= above else "FAILS"
    print(f"{name}: lower in {lo}, higher in {len(hi)} of {len(pairs)}{rs}: {verdict}" + (f"  higher: {hi}" if hi else ""))
    for p, (k, x, c, y) in zip(ps, pairs):
        print(f"    {k:34s}{x.mean():10.4f} vs {c:26s}{y.mean():10.4f}  Holm p {p:.2g}")


def lab(s):
    return f"{s[0][:-4]} {s[1]} N{s[2]}" + (f" k{s[3]}" if len(s) > 3 else "")


def main():
    A = {(s, m, n, c): f for s in SCN for m in MODEL for n in SIZES for c in CAPS
         if (f := load(f"{D}/cap{c}_{s}_{m}_N{n}.csv", RIVALS + (PARITY,)))}
    B = {(v, n): f for v in VARIANTS for n in SIZES if (f := load(f"{D}/var_{v}_museum_mem_gemma2_N{n}.csv", (VARIANTS[v],)))}
    print(f"Part A: {len(A)} of 72 setting-caps; Part B: {len(B)} of 18 variant-settings")
    if len(A) < 72 or len(B) < 18:
        return
    bind = {c: [k for k, f in A.items() if k[3] == c and f(best(f, OVER), OVER).mean() >= 0.0005] for c in CAPS}
    print("the cap binds in " + ", ".join(f"{len(bind[c])} of 24 at {c} nats" for c in CAPS))
    for c in CAPS:
        print(f"    {c} nats: {[lab(k) for k in bind[c]]}")
    for c, tag in ((10, "T0"), (5, "T1b")):
        test(f"{tag} at {c} nats, where the cap binds, PARITY's time over it vs the best rival with revision",
             [(lab(k), A[k](PARITY, OVER), best(A[k], OVER), A[k](best(A[k], OVER), OVER)) for k in bind[c]],
             (len(bind[c]) + 1) // 2)
    print(f"T1a the cap binds in more settings at 5 nats than at 10 ({len(bind[5])} vs {len(bind[10])}): "
          f"{'HOLDS' if len(bind[5]) > len(bind[10]) else 'FAILS'}")
    print(f"T2 at 20 nats the cap binds in at most 2 of 24 ({len(bind[20])}): {'HOLDS' if len(bind[20]) <= 2 else 'FAILS'}")
    test("T3 PARITY's held time at 5 nats vs at 10 (a tighter cap holds longer: 'lower' here counts 10 below 5)",
         [(lab(k[:3]), A[k[:3] + (10,)](PARITY, HELD), "PARITY at 5 nats", A[k](PARITY, HELD)) for k in A if k[3] == 5], 22)
    g = {n: A[("museum_mem", "gemma2", n, 10)] for n in SIZES}
    test("T4 Gemma museum at 10 nats, each variant's time over the cap vs the best rival with revision",
         [(f"{v} N{n}", f(VARIANTS[v], OVER), best(g[n], OVER), g[n](best(g[n], OVER), OVER)) for (v, n), f in B.items()], 14)
    print("-- reported without prediction")
    for c in CAPS:
        test(f"--  {c} nats: mean drift, PARITY vs C-rev, every setting",
             [(lab(k), f(PARITY, DRIFT), "C-rev", f(CREV, DRIFT)) for k, f in A.items() if k[3] == c])
    for c in CAPS:
        ks = [k for k in A if k[3] == c]
        h = np.array([A[k](PARITY, HELD).mean() for k in ks]); fo = np.array([A[k](PARITY, FORCED).mean() for k in ks])
        print(f"    {c} nats: PARITY held {h.min():.1f}-{h.max():.1f} s/agent-h (median {np.median(h):.1f}), "
              f"forced {fo.min():.2f}-{fo.max():.2f} per agent-h")
    for (v, n), f in B.items():
        p = VARIANTS[v]
        print(f"    {v:8s}N{n}: over cap {100 * f(p, OVER).mean():.3f}% (default {100 * g[n](PARITY, OVER).mean():.3f}%), "
              f"drift {f(p, DRIFT).mean():.1f} ({g[n](PARITY, DRIFT).mean():.1f}), held {f(p, HELD).mean():.1f} s/agent-h "
              f"({g[n](PARITY, HELD).mean():.1f}), forced {f(p, FORCED).mean():.2f} ({g[n](PARITY, FORCED).mean():.2f})")


if __name__ == "__main__":
    main()
