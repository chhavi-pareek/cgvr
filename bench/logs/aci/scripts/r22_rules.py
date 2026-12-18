"""Round 22 predictions E1-E5 (STATE.md), coded and committed before the two-exit tables exist. Run from cgvr/:
   .venv/bin/python bench/logs/aci/scripts/r22_rules.py
The two-exit room (llm/exits.py) against the 464 participants of Bode et al. (2015), four models with order-free bf16 tables,
N 200/1000, seeds 240-269. For a crowd, p(c) is the share of participants in condition c who left by the shorter route and
ch(c) the share who changed their mind. Route gap to humans: mean over the 8 conditions of |p(c) - human p(c)|. Route error
of a rationed crowd: the same against the full model's crowd on the same seed (the 'reference' rows). Paired two-sided
Wilcoxon over seeds, Holm over the settings of each prediction, p < 0.01."""
import csv
import os

import numpy as np
from scipy import stats

D = "bench/logs/ieee/r22"
MODEL = ("qwen2.5", "gemma2", "llama3.1", "mistral")
NS = (200, 1000)
BASE = ("cascade/reh 0.2", "cascade", "view_lod", "round_robin")
CREV, PARITY, CR, REF = "cascade/rev-aware", "parity/risk strict reh wait 30", "cascade/rev-aware reh 0.2", "reference"
SEEDS = list(range(240, 270))
H = list(csv.DictReader(open(f"{D}/human/bode2015_figS1.csv")))
HP = np.array([int(r["short"]) / int(r["n"]) for r in H])
HC = np.array([int(r["change"]) / int(r["n"]) for r in H])


def load(cfg, tag, n):
    path = f"{D}/val_{cfg}_exits_{tag}_N{n}.csv"
    if not os.path.exists(path):
        return None
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(r["condition"], {})[int(float(r["seed"]))] = r
    for c in (BASE + (REF,) if cfg == "std" else BASE + (CREV, PARITY, CR, REF)):
        assert sorted(out[c]) == SEEDS, (path, c)

    def get(c, k):
        if k in ("p", "ch"):  # (seeds, 8) shares per condition
            key = "short" if k == "p" else "change"
            return np.array([[float(out[c][s][f"{key}_c{j}"]) / max(float(out[c][s][f"n_c{j}"]), 1) for j in range(8)]
                             for s in SEEDS])
        return np.array([float(out[c][s][k]) for s in SEEDS])
    return get


def runs():
    R = {}
    for tag in MODEL:
        for n in NS:
            std, rev = load("std", tag, n), load("FR", tag, n)
            if std and rev:
                R[("exits", tag, n)] = (std, rev)
    return R


def holm(ps):
    out, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def gap(f, c, human):         # per seed: mean over conditions of |share - human share|
    return np.abs(f(c, "p" if human is HP else "ch") - human).mean(1)


def err(f, c, k="p"):         # per seed: mean over conditions of |share - the full model's share|, same seed
    return np.abs(f(c, k) - f(REF, k)).mean(1)


def test(name, pairs, need=None, above=0):
    """pairs: [(setting, ours, rival name, rival)]. Holds if ours is lower in >= need settings and higher in <= above."""
    ps = holm([1.0 if np.allclose(x, y) else stats.wilcoxon(x, y).pvalue for _, x, _, y in pairs])
    lo = sum(p < 0.01 and x.mean() < y.mean() for p, (_, x, _, y) in zip(ps, pairs))
    hi = [k for p, (k, x, _, y) in zip(ps, pairs) if p < 0.01 and x.mean() > y.mean()]
    verdict = "reported only" if need is None else "HOLDS" if lo >= need and len(hi) <= above else "FAILS"
    print(f"{name}: lower in {lo}, higher in {len(hi)} of {len(pairs)}: {verdict}" + (f"  higher: {hi}" if hi else ""))
    for p, (k, x, c, y) in zip(ps, pairs):
        print(f"    {k[1]:9s}N{k[2]:<5d} {x.mean():9.4f} vs {c:16s}{y.mean():9.4f}  Holm p {p:.2g}")
    return verdict == "HOLDS"


def best(f, pols, metric):
    return min(pols, key=lambda c: metric(f, c).mean())


def main():
    R = runs()
    print(f"runs: {len(R)} of 8 settings; humans: P(shortest) {np.round(HP, 3)}, P(change) {np.round(HC, 3)}")
    if len(R) < 8:
        return
    for pol, short in ((PARITY, "PARITY"), (CREV, "C-rev")):
        test(f"E1 route error of {short} vs the full model's route gap to humans",
             [(s, err(r, pol), "model vs humans", gap(r, REF, HP)) for s, (_, r) in R.items()], 7)
    for pol, short in ((PARITY, "PARITY"), (CREV, "C-rev")):
        d = [(s, gap(r, pol, HP).mean() - gap(r, REF, HP).mean()) for s, (_, r) in R.items()]
        k = sum(v <= 0.05 for _, v in d)
        print(f"E2 {short}: route gap to humans minus the full model's <= 0.05 in {k} of 8: {'HOLDS' if k >= 6 else 'FAILS'}  "
              + ", ".join(f"{s[1]} N{s[2]} {v:+.3f}" for s, v in d))
    test("E3 route error, C-rev vs best standard",
         [(s, err(r, CREV), best(d, BASE, err), err(d, best(d, BASE, err))) for s, (d, r) in R.items()], 6)
    dr = lambda f, c: f(c, "kl_per_agent_h")  # noqa: E731
    test("E4 drift, C-rev vs best standard", [(s, dr(r, CREV), best(d, BASE, dr), dr(d, best(d, BASE, dr))) for s, (d, r) in R.items()], 6)
    ov = lambda f, c: f(c, "over_cap_frac")  # noqa: E731
    others = BASE + (CREV, CR)
    bind = [(s, ov(r, PARITY), best(r, others, ov), ov(r, best(r, others, ov))) for s, (_, r) in R.items()
            if ov(r, best(r, others, ov)).mean() >= 0.0005]
    print(f"E5: the cap binds in {len(bind)} of 8")
    if bind:
        test("E5 time over the cap, PARITY vs best other with revision", bind, (len(bind) + 1) // 2)
    print("-- reported without prediction: the full model against humans (mean over seeds, conditions 0-7 = control, M, W, "
          "W+M, S, S+M, S+W, S+W+M)")
    eff = lambda p: {f: p[[j for j in range(8) if j & b]].mean() - p[[j for j in range(8) if not j & b]].mean()  # noqa: E731
                     for f, b in (("S", 4), ("W", 2), ("M", 1))}
    print("    humans  P(short) " + " ".join(f"{v:.2f}" for v in HP) + "  effects " + str({k: round(v, 3) for k, v in eff(HP).items()})
          + f"  P(change) {HC.mean():.3f}")
    for s, (_, r) in R.items():
        p = r(REF, "p").mean(0)
        print(f"    {s[1]:9s}N{s[2]:<5d} P(short) " + " ".join(f"{v:.2f}" for v in p) + "  effects "
              + str({k: round(v, 3) for k, v in eff(p).items()}) + f"  P(change) {r(REF, 'ch').mean():.3f}"
              + f"  route gap {gap(r, REF, HP).mean():.3f}, change gap {gap(r, REF, HC).mean():.3f}")
    for pol in (PARITY, CREV, CR, "cascade/reh 0.2"):
        test(f"--  change-of-mind error of {pol} vs the full model's change gap to humans",
             [(s, err(r, pol, "ch"), "model vs humans", gap(r, REF, HC)) for s, (_, r) in R.items()])
    test("--  route error, PARITY vs C-rev", [(s, err(r, PARITY), "C-rev", err(r, CREV)) for s, (_, r) in R.items()])
    test("--  time to get out, PARITY vs the full model", [(s, r(PARITY, "t_out"), "reference", r(REF, "t_out")) for s, (_, r) in R.items()])


if __name__ == "__main__":
    main()
