"""Round 20 predictions R1-R6 (STATE.md), coded and committed before the runs. Run from cgvr/:
   .venv/bin/python bench/logs/aci/scripts/r20_rules.py
C-rev with rehearsal (CR) against C-rev, PARITY and cascade with rehearsal, all with prefetch and revision, seeds 180-209.
Paired two-sided Wilcoxon, Holm over the settings of each prediction, p < 0.01."""
import csv
import os

import numpy as np
from scipy import stats

D = "bench/logs/ieee/r20"
SCN = ("museum_mem", "airport_mem", "station_mem")
MODEL = ("qwen2.5", "gemma2", "llama3.1", "mistral")
CR, CREV, PARITY, CREH = "cascade/rev-aware reh 0.2", "cascade/rev-aware", "parity/risk strict reh wait 30", "cascade/reh 0.2"
SEEDS = list(range(180, 210))
DRIFT, OVER, TV, P99 = "kl_per_agent_h", "over_cap_frac", "crowd_tv", "person_p99"


def runs(stage, sizes):
    R = {}
    for scn in SCN:
        for tag in MODEL:
            for n in sizes:
                path = f"{D}/{stage}_FR_{scn}_{tag}_N{n}.csv"
                if not os.path.exists(path):
                    continue
                out = {}
                for r in csv.DictReader(open(path)):
                    out.setdefault(r["condition"], {})[int(float(r["seed"]))] = r
                for c in (CR, CREV, PARITY, CREH):
                    assert sorted(out[c]) == SEEDS, (path, c)
                R[(scn, tag, n)] = lambda c, k, out=out: np.array([float(out[c][s][k]) for s in SEEDS])
    return R


def holm(ps):
    out, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def test(name, R, a, b, k, need=None, max_hi=0, only=None):
    """a against b on k: holds if a is significantly lower in >= need settings and higher in <= max_hi (need None: only the
    upper limit on 'higher' is predicted)."""
    keys = [s for s in R if only is None or s in only]
    xs = [(s, R[s](a, k), R[s](b, k)) for s in keys]
    ps = holm([1.0 if np.allclose(x, y) else stats.wilcoxon(x, y).pvalue for _, x, y in xs])
    lo = sum(p < 0.01 and x.mean() < y.mean() for p, (_, x, y) in zip(ps, xs))
    hi = [s for p, (s, x, y) in zip(ps, xs) if p < 0.01 and x.mean() > y.mean()]
    q = np.array([x.mean() / y.mean() for _, x, y in xs if y.mean() > 0])
    ok = (need is None or lo >= need) and len(hi) <= max_hi
    print(f"{name}: lower in {lo}, higher in {len(hi)} of {len(xs)}; median ratio {np.median(q):.2f} ({q.min():.2f}-{q.max():.2f}): "
          f"{'reported only' if max_hi == 99 else 'HOLDS' if ok else 'FAILS'}" + (f"  higher: {hi}" if hi else ""))
    for p, (s, x, y) in zip(ps, xs):
        print(f"    {s[0][:-4]:8s}{s[1]:9s}N{s[2]}  {x.mean():9.4f} vs {y.mean():9.4f}  Holm p {p:.2g}")
    return ok


def main():
    R, H = runs("val", (1000, 2000)), runs("half", (2000,))
    print(f"x1: {len(R)} of 24 settings; x0.5: {len(H)} of 12 pairs")
    if len(R) < 24 or len(H) < 12:
        return
    ok = [test("R1 x0.5 drift, CR vs C-rev", H, CR, CREV, DRIFT, need=8),
          test("R2 x0.5 drift, CR vs C-rev, Gemma and Mistral museums", H, CR, CREV, DRIFT, need=2,
               only={("museum_mem", "gemma2", 2000), ("museum_mem", "mistral", 2000)}),
          test("R3 x0.5 drift, CR vs PARITY (higher in none)", H, CR, PARITY, DRIFT),
          test("R4 x1 drift, CR vs C-rev (higher in at most 6)", R, CR, CREV, DRIFT, max_hi=6),
          test("R5 x1 drift, CR vs PARITY", R, CR, PARITY, DRIFT, need=16),
          test("R6 x1 over the cap, PARITY vs CR, Gemma museum", R, PARITY, CR, OVER, need=2,
               only={("museum_mem", "gemma2", 1000), ("museum_mem", "gemma2", 2000)})]
    print("adoption (R1, R3, R4, R5 all hold):", "C-rev with rehearsal replaces C-rev" if all(ok[i] for i in (0, 2, 3, 4)) else "keep C-rev")
    for nm, RR in (("x1", R), ("x0.5", H)):
        for k in (OVER, TV, P99):
            test(f"--  {nm} {k}, CR vs C-rev (reported only)", RR, CR, CREV, k, max_hi=99)
        test(f"--  {nm} drift, CR vs cascade with rehearsal (reported only)", RR, CR, CREH, DRIFT, max_hi=99)


if __name__ == "__main__":
    main()
