"""Round 19 predictions V1-V6 and H1-H2 (STATE.md), coded and committed before the runs. Run from cgvr/:
   .venv/bin/python bench/logs/aci/scripts/r19_rules.py
Paired two-sided Wilcoxon over seeds 150-179, Holm over the settings of each prediction, p < 0.01. "Best" is the policy with
the lowest mean of that metric in that setting, chosen on the same seeds, which favours the baselines."""
import csv
import os

import numpy as np
from scipy import stats

D = "bench/logs/ieee/r19"
SCN = ("museum_mem", "airport_mem", "station_mem")
MODEL = ("qwen2.5", "gemma2", "llama3.1", "mistral")
BASE = ("cascade/reh 0.2", "cascade", "view_lod", "round_robin")
CREV, PARITY = "cascade/rev-aware", "parity/risk strict reh wait 30"
SEEDS = list(range(150, 180))
DRIFT, TV, P99, OVER = "kl_per_agent_h", "crowd_tv", "person_p99", "over_cap_frac"


def load(stage, cfg, scn, tag, n):
    path = f"{D}/{stage}_{cfg}_{scn}_{tag}_N{n}.csv"
    if not os.path.exists(path):
        return None
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(r["condition"], {})[int(float(r["seed"]))] = r
    want = BASE if cfg == "std" else BASE + (CREV, PARITY)
    for c in want:
        assert sorted(out[c]) == SEEDS, (path, c, "seeds")
    return lambda c, k: np.array([float(out[c][s][k]) for s in SEEDS])


def runs(stage, sizes):
    R = {}
    for scn in SCN:
        for tag in MODEL:
            for n in sizes:
                std, rev = load(stage, "std", scn, tag, n), load(stage, "FR", scn, tag, n)
                if std and rev:
                    R[(scn, tag, n)] = (std, rev)
    return R


def holm(ps):
    out, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def best(f, pols, k):
    return min(pols, key=lambda c: f(c, k).mean())


def test(name, pairs, need=None, above=0):
    """pairs: [(setting, C-rev, rival name, rival)]. Holds if C-rev is lower in >= need settings and higher in <= above."""
    ps = holm([1.0 if np.allclose(x, y) else stats.wilcoxon(x, y).pvalue for _, x, _, y in pairs])
    lo = sum(p < 0.01 and x.mean() < y.mean() for p, (_, x, _, y) in zip(ps, pairs))
    hi = [k for p, (k, x, _, y) in zip(ps, pairs) if p < 0.01 and x.mean() > y.mean()]
    ratio = np.array([x.mean() / y.mean() for _, x, _, y in pairs if y.mean() > 0])
    verdict = "reported only" if need is None else "HOLDS" if lo >= need and len(hi) <= above else "FAILS"
    print(f"{name}: lower in {lo}, higher in {len(hi)} of {len(pairs)}; median ratio {np.median(ratio):.2f} "
          f"({ratio.min():.2f}-{ratio.max():.2f}): {verdict}" + (f"  higher: {hi}" if hi else ""))
    for p, (k, x, c, y) in zip(ps, pairs):
        print(f"    {k[0][:-4]:8s}{k[1]:9s}N{k[2]}  {x.mean():9.4f} vs {c:16s}{y.mean():9.4f}  Holm p {p:.2g}")


def main():
    R, H = runs("val", (1000, 2000)), runs("half", (2000,))
    print(f"x1: {len(R)} of 24 settings; x0.5: {len(H)} of 12 pairs")
    if len(R) == 24:
        vs_std = lambda k: [(s, r(CREV, k), best(d, BASE, k), d(best(d, BASE, k), k)) for s, (d, r) in R.items()]  # noqa: E731
        test("V1 drift, C-rev vs best standard", vs_std(DRIFT), 22)
        test("V2 drift, C-rev vs cascade with revision (pricing alone)",
             [(s, r(CREV, DRIFT), "cascade", r("cascade", DRIFT)) for s, (_, r) in R.items()], 22)
        test("V3 drift, C-rev vs best other baseline with revision",
             [(s, r(CREV, DRIFT), best(r, BASE, DRIFT), r(best(r, BASE, DRIFT), DRIFT)) for s, (_, r) in R.items()], 18)
        test("V4 crowd TV, C-rev vs best standard", vs_std(TV), 20)
        test("V5 person p99, C-rev vs best standard", vs_std(P99), 16)
        gm = [(s, r(PARITY, OVER), "C-rev", r(CREV, OVER)) for s, (_, r) in R.items() if s[:2] == ("museum_mem", "gemma2")]
        test("V6 time over the cap, PARITY vs C-rev, Gemma museum", gm, 2)
        test("--  time over the cap, C-rev vs best standard", vs_std(OVER))
        test("--  drift, C-rev vs PARITY with revision",
             [(s, r(CREV, DRIFT), "PARITY", r(PARITY, DRIFT)) for s, (_, r) in R.items()])
    if len(H) == 12:
        test("H1 x0.5 drift, C-rev vs best standard",
             [(s, r(CREV, DRIFT), best(d, BASE, DRIFT), d(best(d, BASE, DRIFT), DRIFT)) for s, (d, r) in H.items()], 10)
        test("H2 x0.5 drift, C-rev vs cascade with revision",
             [(s, r(CREV, DRIFT), "cascade", r("cascade", DRIFT)) for s, (_, r) in H.items()], 10)
        test("--  x0.5 drift, C-rev vs best other baseline with revision",
             [(s, r(CREV, DRIFT), best(r, BASE, DRIFT), r(best(r, BASE, DRIFT), DRIFT)) for s, (_, r) in H.items()])


if __name__ == "__main__":
    main()
