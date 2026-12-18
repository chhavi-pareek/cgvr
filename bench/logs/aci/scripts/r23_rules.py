"""Round 23 predictions L1-L4 (STATE.md), coded and committed before the runs. Run from cgvr/:
   .venv/bin/python bench/logs/aci/scripts/r23_rules.py
Qwen2.5-32B-Instruct (AWQ tables from an A100) in the three scenarios with memory, N 1000 and 2000, seeds 270-299, at the
laptop 7B's budget (speed 1) and at the 32B's own (speed 0.301, its A100 single-call latency 3.33 times the 7B's).
Standard (std) and prefetch + revision (FR) configurations. Paired two-sided Wilcoxon over seeds, Holm over the settings of
each prediction, p < 0.01. "Best" is chosen on the same seeds, which favours the rival."""
import csv
import os

import numpy as np
from scipy import stats

D = "bench/logs/ieee/r23"
SCN = ("museum_mem", "airport_mem", "station_mem")
SIZES = (1000, 2000)
SPEEDS = ("1", "0.301")
BASE = ("cascade/reh 0.2", "cascade", "view_lod", "round_robin")
CREV, CR, PARITY = "cascade/rev-aware", "cascade/rev-aware reh 0.2", "parity/risk strict reh wait 30"
SEEDS = list(range(270, 300))
DRIFT, P99, OVER = "kl_per_agent_h", "person_p99", "over_cap_frac"


def load(cfg, scn, n, sp):
    path = f"{D}/val_{cfg}_{scn}_qwen2.5_32b_N{n}_x{sp}.csv"
    if not os.path.exists(path):
        return None
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(r["condition"], {})[int(float(r["seed"]))] = r
    for c in (BASE + (PARITY,) if cfg == "std" else BASE + (PARITY, CREV, CR)):
        assert sorted(out[c]) == SEEDS, (path, c)
    return lambda c, k: np.array([float(out[c][s][k]) for s in SEEDS])


def holm(ps):
    out, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def best(f, pols, k):
    return min(pols, key=lambda c: f(c, k).mean())


def test(name, pairs, need=None, above=0):
    """pairs: [(setting, x, rival name, rival)]. Holds if x is lower in >= need settings and higher in <= above."""
    ps = holm([1.0 if np.allclose(x, y) else stats.wilcoxon(x, y).pvalue for _, x, _, y in pairs])
    lo = sum(p < 0.01 and x.mean() < y.mean() for p, (_, x, _, y) in zip(ps, pairs))
    hi = [k for p, (k, x, _, y) in zip(ps, pairs) if p < 0.01 and x.mean() > y.mean()]
    ratio = np.array([x.mean() / y.mean() for _, x, _, y in pairs if y.mean() > 0])
    verdict = "reported only" if need is None else "HOLDS" if lo >= need and len(hi) <= above else "FAILS"
    print(f"{name}: lower in {lo}, higher in {len(hi)} of {len(pairs)}; median ratio {np.median(ratio):.2f} "
          f"({ratio.min():.2f}-{ratio.max():.2f}): {verdict}" + (f"  higher: {hi}" if hi else ""))
    for p, (k, x, c, y) in zip(ps, pairs):
        print(f"    {k[0][:-4]:8s}N{k[1]:<5d}x{k[2]:6s}{x.mean():9.4f} vs {c[:22]:22s}{y.mean():9.4f}  Holm p {p:.2g}")
    return verdict == "HOLDS"


def main():
    R = {(s, n, sp): (std, rev) for s in SCN for n in SIZES for sp in SPEEDS
         if (std := load("std", s, n, sp)) and (rev := load("FR", s, n, sp))}
    print(f"{len(R)} of 12 settings")
    if len(R) < 12:
        return
    one = {k: v for k, v in R.items() if k[2] == "1"}
    test("L1 C-rev's drift vs the best standard baseline (speed 1)",
         [(k, r(CREV, DRIFT), best(s, BASE, DRIFT), s(best(s, BASE, DRIFT), DRIFT)) for k, (s, r) in one.items()], 5, 0)
    test("L2 revision lowers each standard policy's drift (speed 1, FR vs std, 4 policies x 6 settings)",
         [(k + (c,), r(c, DRIFT), "std " + c, s(c, DRIFT)) for k, (s, r) in one.items() for c in BASE], 18, 0)
    others = BASE + (CREV, CR)
    bind = [k for k, (s, r) in R.items() if r(best(r, others, OVER), OVER).mean() >= 0.0005]
    slow = [k for k in bind if k[2] == "0.301"]
    print(f"L3: the cap binds with revision in {len(slow)} of 6 settings at speed 0.301 (>= 2): "
          f"{'HOLDS' if len(slow) >= 2 else 'FAILS'}; binding anywhere: {bind}")
    if bind:
        test("L4 time over the cap where it binds, PARITY vs the best other with revision",
             [(k, R[k][1](PARITY, OVER), best(R[k][1], others, OVER), R[k][1](best(R[k][1], others, OVER), OVER)) for k in bind],
             (len(bind) + 1) // 2)
    print("-- reported without prediction")
    test("--  drift, PARITY vs C-rev (FR)", [(k, r(PARITY, DRIFT), "C-rev", r(CREV, DRIFT)) for k, (s, r) in R.items()])
    test("--  person p99, PARITY vs C-rev (FR)", [(k, r(PARITY, P99), "C-rev", r(CREV, P99)) for k, (s, r) in R.items()])
    test("--  drift, C-rev vs the best standard baseline (speed 0.301)",
         [(k, r(CREV, DRIFT), best(s, BASE, DRIFT), s(best(s, BASE, DRIFT), DRIFT)) for k, (s, r) in R.items() if k[2] != "1"])
    test("--  drift, C-rev+r vs C-rev", [(k, r(CR, DRIFT), "C-rev", r(CREV, DRIFT)) for k, (s, r) in R.items()])
    for k, (s, r) in R.items():
        print(f"    {k[0][:-4]:8s}N{k[1]:<5d}x{k[2]:6s} cached C-rev {r(CREV, 'cached_frac').mean():.3f}  over cap: PARITY "
              f"{100 * r(PARITY, OVER).mean():.3f}% C-rev {100 * r(CREV, OVER).mean():.3f}%  PARITY held "
              f"{r(PARITY, 'stall_per_agent_h').mean():.1f} s/agent-h, forced {r(PARITY, 'forced_per_agent_h').mean():.2f}")


if __name__ == "__main__":
    main()
