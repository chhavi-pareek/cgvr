"""Round 25 predictions K1-K4 (STATE.md), coded and committed before the runs. Run from cgvr/:
   .venv/bin/python bench/logs/aci/scripts/r25_rules.py
Crowds of 5000, 10000 and 20000 agents, Qwen and Gemma, three scenarios, prefetch and revision only, seeds 300-329.
Paired two-sided Wilcoxon over seeds, Holm over the settings of each prediction, p < 0.01. "Best" is the policy with the
lowest mean of that metric in that setting, chosen on the same seeds, which favours the baselines."""
import csv
import os

import numpy as np
from scipy import stats

D = "bench/logs/ieee/r25"
SCN = ("museum_mem", "airport_mem", "station_mem")
MODEL = ("qwen2.5", "gemma2")
SIZES = (5000, 10000, 20000)
BASE = ("cascade/reh 0.2", "cascade", "view_lod", "round_robin")
CREV, CR, PARITY = "cascade/rev-aware", "cascade/rev-aware reh 0.2", "parity/risk strict reh wait 30"
SEEDS = list(range(300, 330))
DRIFT, P99, OVER = "kl_per_agent_h", "person_p99", "over_cap_frac"


def load(scn, tag, n):
    path = f"{D}/val_FR_{scn}_{tag}_N{n}.csv"
    if not os.path.exists(path):
        return None
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(r["condition"], {})[int(float(r["seed"]))] = r
    for c in BASE + (CREV, CR, PARITY):
        assert sorted(out[c]) == SEEDS, (path, c, "seeds")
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
        print(f"    {k[0][:-4]:8s}{k[1]:9s}N{k[2]:<6d}{x.mean():9.4f} vs {c:16s}{y.mean():9.4f}  Holm p {p:.2g}")


def main():
    R = {(s, m, n): f for s in SCN for m in MODEL for n in SIZES if (f := load(s, m, n))}
    print(f"{len(R)} of 18 settings")
    if len(R) < 18:
        return
    others = BASE + (CREV, CR)
    test("K1 drift, C-rev vs best other baseline with revision",
         [(s, r(CREV, DRIFT), best(r, BASE, DRIFT), r(best(r, BASE, DRIFT), DRIFT)) for s, r in R.items()], 12, 3)
    bind = [s for s, r in R.items() if r(best(r, others, OVER), OVER).mean() >= 0.0005]
    gm = all(("museum_mem", "gemma2", n) in bind for n in SIZES)
    print(f"K2: the cap binds with revision in {len(bind)} of 18, every Gemma museum {gm}: "
          f"{'HOLDS' if len(bind) >= 4 and gm else 'FAILS'}  {bind}")
    if bind:
        test("K3 time over the cap where it binds, PARITY vs best other with revision",
             [(s, R[s](PARITY, OVER), best(R[s], others, OVER), R[s](best(R[s], others, OVER), OVER)) for s in bind],
             (len(bind) + 1) // 2)
        test("K4 drift where the cap binds, PARITY vs C-rev",
             [(s, R[s](PARITY, DRIFT), "C-rev", R[s](CREV, DRIFT)) for s in bind], (len(bind) + 1) // 2, len(bind))
    print("-- reported without prediction")
    test("--  drift, PARITY vs C-rev, every setting", [(s, r(PARITY, DRIFT), "C-rev", r(CREV, DRIFT)) for s, r in R.items()])
    test("--  person p99, PARITY vs C-rev", [(s, r(PARITY, P99), "C-rev", r(CREV, P99)) for s, r in R.items()])
    test("--  drift, C-rev with rehearsal vs C-rev", [(s, r(CR, DRIFT), "C-rev", r(CREV, DRIFT)) for s, r in R.items()])
    for s, r in R.items():
        print(f"    {s[0][:-4]:8s}{s[1]:9s}N{s[2]:<6d}cached C-rev {r(CREV, 'cached_frac').mean():.3f}  "
              f"over cap: PARITY {100 * r(PARITY, OVER).mean():.3f}% C-rev {100 * r(CREV, OVER).mean():.3f}%  "
              f"PARITY held {r(PARITY, 'stall_per_agent_h').mean():.1f} s/agent-h, forced {r(PARITY, 'forced_per_agent_h').mean():.2f}")


if __name__ == "__main__":
    main()
