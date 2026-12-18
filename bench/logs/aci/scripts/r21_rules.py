"""Round 21 predictions F0-F4 (STATE.md), coded and committed before the free-text tables exist. Run from cgvr/:
   .venv/bin/python bench/logs/aci/scripts/r21_rules.py
The free-text museum (llm/freetext.py), four models with bf16 tables from vLLM, N 1000/2000, seeds 210-239.
Paired two-sided Wilcoxon over seeds, Holm over the settings of each prediction, p < 0.01. "Best" is the policy with the
lowest mean of that metric in that setting, chosen on the same seeds, which favours the baselines."""
import csv
import glob
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, ".")
from llm import freetext, museum_mem, policy  # noqa: E402

D = "bench/logs/ieee/r21"
SCN = ("museum_freetext",)
MODEL = ("qwen2.5", "gemma2", "llama3.1", "mistral")
FULL = {"qwen2.5": "qwen2.5:7b", "gemma2": "gemma2:9b", "llama3.1": "llama3.1:8b", "mistral": "mistral:7b"}
BASE = ("cascade/reh 0.2", "cascade", "view_lod", "round_robin")
CREV, PARITY, CR = "cascade/rev-aware", "parity/risk strict reh wait 30", "cascade/rev-aware reh 0.2"
SEEDS = list(range(210, 240))
DRIFT, TV, P99, OVER = "kl_per_agent_h", "crowd_tv", "person_p99", "over_cap_frac"


def load(stage, cfg, scn, tag, n):
    path = f"{D}/{stage}_{cfg}_{scn}_{tag}_N{n}.csv"
    if not os.path.exists(path):
        return None
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(r["condition"], {})[int(float(r["seed"]))] = r
    want = BASE if cfg == "std" else BASE + (CREV, PARITY, CR)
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
    """pairs: [(setting, ours, rival name, rival)]. Holds if ours is lower in >= need settings and higher in <= above."""
    ps = holm([1.0 if np.allclose(x, y) else stats.wilcoxon(x, y).pvalue for _, x, _, y in pairs])
    lo = sum(p < 0.01 and x.mean() < y.mean() for p, (_, x, _, y) in zip(ps, pairs))
    hi = [k for p, (k, x, _, y) in zip(ps, pairs) if p < 0.01 and x.mean() > y.mean()]
    ratio = np.array([x.mean() / y.mean() for _, x, _, y in pairs if y.mean() > 0])
    verdict = "reported only" if need is None else "HOLDS" if lo >= need and len(hi) <= above else "FAILS"
    print(f"{name}: lower in {lo}, higher in {len(hi)} of {len(pairs)}; median ratio {np.median(ratio):.2f} "
          f"({ratio.min():.2f}-{ratio.max():.2f}): {verdict}" + (f"  higher: {hi}" if hi else ""))
    for p, (k, x, c, y) in zip(ps, pairs):
        print(f"    {k[0][:-4]:8s}{k[1]:9s}N{k[2]}  {x.mean():9.4f} vs {c:16s}{y.mean():9.4f}  Holm p {p:.2g}")


def f0():
    """F0, from the tables: the thought moves the answer against the memory sentence, same back end (vLLM bf16)."""
    ok = True
    for tag in MODEL:
        mm = sorted(glob.glob(f"bench/logs/ieee/gpu/*/{FULL[tag].replace(':', '_')}_museum_mem_bf16.npy"))
        path = policy.table_path(FULL[tag], freetext)
        if not mm or not os.path.exists(path):
            print(f"F0 {tag}: table missing"); ok = False; continue
        t = np.load(path)
        P, Q = t["P"], np.repeat(np.load(mm[-1]), freetext.T, axis=0)  # the latest GPU run of the sentence table
        tv = 0.5 * np.abs(P - Q).sum(1)
        diff = (P.argmax(1) != Q.argmax(1)).mean()
        hold = tv.mean() >= 0.05 and diff >= 0.05
        ok &= hold
        lm = t["letter_mass"] if "letter_mass" in t.files else np.ones(len(P))
        print(f"F0 {tag}: mean TV to the sentence {tv.mean():.3f}, top action differs at {100 * diff:.1f}%, "
              f"letter mass median {np.median(lm):.3f} min {lm.min():.3f} ({os.path.basename(mm[-1])}): {'HOLDS' if hold else 'FAILS'}")
    return ok


def main():
    f0()
    R = runs("val", (1000, 2000))
    print(f"runs: {len(R)} of 8 settings")
    if len(R) < 8:
        return
    vs_std = lambda o, k: [(s, r(o, k), best(d, BASE, k), d(best(d, BASE, k), k)) for s, (d, r) in R.items()]  # noqa: E731
    test("F1 drift, C-rev vs best standard", vs_std(CREV, DRIFT), 6)
    test("F2 drift, C-rev vs cascade with revision (pricing alone)",
         [(s, r(CREV, DRIFT), "cascade", r("cascade", DRIFT)) for s, (_, r) in R.items()], 6)
    others = BASE + (CREV, CR)
    bind = [(s, r(PARITY, OVER), best(r, others, OVER), r(best(r, others, OVER), OVER)) for s, (_, r) in R.items()
            if r(best(r, others, OVER), OVER).mean() >= 0.0005]
    print(f"F3: the cap binds (best other with revision >= 0.05% over) in {len(bind)} of 8")
    if bind:
        test("F3 time over the cap, PARITY vs best other with revision, where the cap binds", bind, (len(bind) + 1) // 2)
    test("F4 drift, with revision vs without, the four standard policies",
         [((s[0], f"{s[1]} {c[:9]}", s[2]), r(c, DRIFT), "std", d(c, DRIFT)) for s, (d, r) in R.items() for c in BASE], 24)
    test("--  drift, C-rev with rehearsal vs C-rev", [(s, r(CR, DRIFT), "C-rev", r(CREV, DRIFT)) for s, (_, r) in R.items()])
    test("--  drift, PARITY vs C-rev", [(s, r(PARITY, DRIFT), "C-rev", r(CREV, DRIFT)) for s, (_, r) in R.items()])
    test("--  time over the cap, PARITY vs best standard", vs_std(PARITY, OVER))
    test("--  crowd TV, C-rev vs best standard", vs_std(CREV, TV))
    test("--  person p99, C-rev vs best standard", vs_std(CREV, P99))
    for s, (d, r) in R.items():
        print(f"    cached share {s[1]:9s}N{s[2]}: " + ", ".join(f"{c} {r(c, 'cached_frac').mean():.3f}" for c in (PARITY, CREV, "cascade/reh 0.2")))


if __name__ == "__main__":
    main()
