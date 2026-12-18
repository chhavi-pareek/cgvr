"""LLM-driven agents: which decisions get the model, and how far does everyone else drift?

    python -m bench.llm_agents                     # 100 / 300 / 1000 / 2000 agents, 30 min, 2 seeds

The model is qwen2.5:7b through Ollama (llm/policy.py), one call ~0.69 s, so it can serve about
1.3 decisions a second. Everything below spends that same budget; only the choice of WHICH
decisions get the model differs. The divergence of every surrogate decision is measured against
the model's exact answer for that situation (tabulated once, never shown to the scheduler).

  reference       every decision by the model, instantly -- the behaviour being approximated
  parity          ledger + worst-case charge for unseen situations + salience x drift
  view_lod        the LOD way: agents the viewer can see first, then the rest; no ledger
  round_robin     everyone in turn; no ledger
  parity/wait W   the ledger holds an agent at most W seconds, then it decides by the surrogate and
                  the overflow is counted (forced/agent-h)
  cascade         the LLM-cascade rule: the least confident surrogate decisions first; no ledger
  parity_nocap    PARITY's priority with the ledger switched off (the ablation)
  surrogate_only  never ask the model after warm-up

    python -m bench.llm_agents --scenario museum   # an evacuation: every context changes at the alarm
    python -m bench.llm_agents --rehearse 0.2      # adds PARITY buying replies ahead (llm/schedule.py)
    python -m bench.llm_agents --model qwen2.5:14b # another reference model
    python -m bench.llm_agents --order-free        # the reference asked with the options shuffled
    python -m bench.llm_agents --scenario museum_mem --cache --risk 0.2 0.5 --rehearse 0.2 --aci 0.02 --ablate
                                                   # memory in the prompt (5184 contexts), every policy
                                                   # with the reply cache, PARITY with and without its parts

With more than two seeds each column is the mean with a 95% t-interval over seeds, and every
policy is also compared with PARITY seed by seed (same station, same arrivals: paired).

    python -m bench.llm_agents --novel             # contexts that never repeat
    python -m bench.llm_agents --menu              # a smaller model (1.5B) as a middle option

With --novel no paid reply is ever reused as an exact bound (as when memory or dialogue makes every
prompt unique), and PARITY's charge for a surrogate decision is the worst case, a plug-in estimate
with no margin, the split-conformal bound, or conformal risk control (llm/schedule.py DriftBound).
Coverage is the share of surrogate decisions whose true drift was at most what was charged;
overflow is the share of stretches (from one model decision, or a new person, to the next) whose
TRUE drift passed the cap -- the quantity risk control bounds by delta.
"""
import argparse
import csv

import numpy as np
from scipy import stats

from llm import airport_mem, exits, museum, museum_mem, museum_phased, reworded, station, station_mem
from llm.policy import build_rotations, build_table
from llm.granular import granular, table as granular_table
from llm.schedule import Run

# crowd outcomes printed per scenario (Station.outcomes / Museum.outcomes)
OUTCOMES = {"station": ("boarded", "missed"), "station_mem": ("boarded", "missed"), "airport_mem": ("boarded", "missed"), "museum": ("t50", "inside", "w1"), "museum_mem": ("t50", "inside", "w1"), "museum_phased": ("t50", "inside", "w1"), "museum_reworded": ("t50", "inside", "w1"), "museum_freetext": ("t50", "inside", "w1"), "exits": ("short_pct", "change_pct", "t_out")}


def evac_w1(run, ref):
    """W1 (seconds) between a run's evacuation-time distribution and the reference's with the same
    seed: the area between the two evacuation curves on the 30 s grid, over 600 s after the alarm."""
    return 30.0 * float(np.abs(run["curve"] - ref["curve"]).sum())

POLICIES = ("parity", "parity_nocap", "cascade", "view_lod", "round_robin", "surrogate_only")


def ci(x):
    """Mean and half-width of the 95% t-interval over seeds."""
    x = np.asarray(x, float)
    if x.size < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))


def paired(base, other, key):
    """PARITY minus another policy, seed by seed: mean difference, its 95% interval, the Wilcoxon
    signed-rank p-value, and how many seeds PARITY was lower on."""
    d = np.array([b[key] - o[key] for b, o in zip(base, other)])
    m, h = ci(d)
    p = stats.wilcoxon(d).pvalue if d.size >= 5 and np.any(d != 0) else float("nan")
    return m, h, p, int((d < 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", type=int, default=[100, 300, 1000, 2000])
    ap.add_argument("--seconds", type=int, default=1800)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--cap", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=0.5, help="kernel width of the charge prediction (sensitivity only)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="serve every call this many times faster (budget x speed; e.g. batched serving); sensitivity only")
    ap.add_argument("--novel", action="store_true")
    ap.add_argument("--menu", action="store_true", help="add the small model (qwen2.5:1.5b) as a middle option")
    ap.add_argument("--scenario", choices=("station", "station_mem", "museum", "museum_mem", "museum_phased", "airport_mem", "museum_reworded", "museum_freetext", "exits"), default="station")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--rehearse", type=float, default=0.0, help="also run PARITY with this rehearsal share")
    ap.add_argument("--max-wait", nargs="+", type=float, default=[],
                    help="also run PARITY with each of these bounded waits (seconds; with --rehearse, rehearsing too)")
    ap.add_argument("--risk", nargs=2, type=float, default=None, metavar=("ALPHA", "SHARE"),
                    help="also run PARITY with risk charges: per-stretch risk budget ALPHA, calibration SHARE of the budget")
    ap.add_argument("--aci", type=float, default=None, metavar="GAMMA",
                    help="with --risk, also run PARITY with the risk level adapted online (ACI, step GAMMA)")
    ap.add_argument("--aci-mode", choices=("cal", "spent"), default="cal",
                    help="what ACI scores: calibration residuals, or spent charges once their contexts are answered")
    ap.add_argument("--ablate", action="store_true",
                    help="with --risk, also run PARITY without each of its parts: the conformal margin, the "
                         "value-aware queue, the self-sized calibration share, the cap")
    ap.add_argument("--cache", action="store_true",
                    help="every policy decides at an already answered context by the cached reply")
    ap.add_argument("--fixed-share", action="store_true",
                    help="with --risk, a fixed calibration share SHARE instead of one sized by its value "
                         "(--ablate then adds the self-sized share as the variant)")
    ap.add_argument("--fill", action="store_true",
                    help="every policy spends the budget it leaves unspent on replies next to the crowd's contexts")
    ap.add_argument("--spill", action="store_true",
                    help="with --risk, also run the full method with the calibration budget it cannot hold "
                         "spilled into the main budget (post hoc; the frozen method leaves it unspent)")
    ap.add_argument("--debit", action="store_true",
                    help="with --risk, also run the full method with a held agent's request paid from the call "
                         "budget (post hoc; the frozen method does not charge it); with --spill, also both")
    ap.add_argument("--wcp", nargs=2, type=float, default=None, metavar=("WTAU", "WDECAY"),
                    help="with --risk, also run matched PARITY (spill and debit) with a weighted margin: residuals "
                         "weighted by context distance (exp(-h / WTAU); 0 = off) and age (WDECAY ** age; 1 = off)")
    ap.add_argument("--slack", action="store_true",
                    help="with --risk, also run matched PARITY ranking optional requests by expected drift (vexp) "
                         "and with the self-sized calibration share (selfcal); post hoc")
    ap.add_argument("--strict", action="store_true",
                    help="with --risk, also run matched PARITY whose held and mandatory requests may not run the budget "
                         "into debt (post hoc)")
    ap.add_argument("--strata", action="store_true",
                    help="with --strict and --wcp, also run the weighted margin with residuals counted only within the "
                         "same state of the scenario's known event (the museum's alarm; post hoc)")
    ap.add_argument("--oracle", action="store_true",
                    help="post hoc upper bounds: matched (strict) PARITY charged the true drift with no calibration share, "
                         "and cascade escalating the decisions with the largest true drift (both read the answer table)")
    ap.add_argument("--cascade-hold", action="store_true",
                    help="post hoc baseline: also run cascade holding an agent whose reply for this very decision is in "
                         "flight, at most the first --max-wait seconds")
    ap.add_argument("--serve", choices=("fwd", "sharp"), default="fwd",
                    help="post hoc (round 8): every policy's surrogate served as fitted (fwd) or sharpened for the charged KL")
    ap.add_argument("--local", action="store_true",
                    help="post hoc (round 8): also PARITY (strict) sharpening only where its kernel says it pays (with --serve sharp)")
    ap.add_argument("--prefetch", nargs="+", type=float, default=None, metavar="SECONDS",
                    help="post hoc (round 8): rehearsal and fill first ask the contexts people will be in at these horizons")
    ap.add_argument("--revise", type=float, default=None, metavar="SECONDS",
                    help="post hoc (round 10): every policy's surrogate decisions are revised, exactly, by the model's answer "
                         "at their context if it lands within this many seconds while the person is still carrying them out")
    ap.add_argument("--rev-aware", choices=("charge", "ledger"), default=None,
                    help="post hoc (round 10, with --revise): PARITY prices calls by the charges they would remove, revisions "
                         "included; also runs cascade pricing them by its own score (cascade/rev-aware)")
    ap.add_argument("--count", nargs="+", type=int, default=[], metavar="K",
                    help="post hoc baseline (round 14, with --risk and --strict): also run matched PARITY charging every "
                         "surrogate decision cap / K (K per stretch), with no calibration share")
    ap.add_argument("--adapt", type=float, default=None, metavar="FLOOR",
                    help="post hoc (round 16, with --risk, --strict and --revise): also run the ledger on C-rev's ranking with "
                         "adaptive shares (calibration from FLOOR, rehearsal from 0, scaled by mandatory demand) at each --adapt-cap")
    ap.add_argument("--adapt-cap", nargs="+", type=float, default=[10.0])
    ap.add_argument("--visit", nargs="+", type=float, default=None, metavar="RATE",
                    help="post hoc (round 24, with --risk and --strict): also run PARITY with a per-person visit ledger that "
                         "drains RATE nats a second and never empties at a model decision, depth --visit-cap")
    ap.add_argument("--visit-cap", nargs="+", type=float, default=[20.0])
    ap.add_argument("--policies", nargs="+", default=None, help="only these conditions (names as printed)")
    ap.add_argument("--base", default=None, help="the condition every other is compared with, seed by seed (default: the first)")
    ap.add_argument("--granular", type=int, default=1, metavar="K",
                    help="post hoc (round 13): every context gains a factor with K values the model ignores")
    ap.add_argument("--kernel", choices=("dense", "factored"), default="dense",
                    help="post hoc (round 15): the charge-prediction kernel applied factor by factor, O(contexts) memory")
    ap.add_argument("--surrogate", choices=("distilled", "marginal", "pairwise"), default="distilled",
                    help="post hoc (round 12): pairwise adds every interaction of two context factors")
    ap.add_argument("--csv", default=None, help="also write one row per run (policy, N, seed, every summary field)")
    ap.add_argument("--order-free", action="store_true",
                    help="reference = the model with the options in a random order (mean over six rotations)")
    a = ap.parse_args()
    scn = {"museum": museum, "museum_mem": museum_mem, "station_mem": station_mem, "airport_mem": airport_mem, "museum_phased": museum_phased, "museum_reworded": reworded, "exits": exits}.get(a.scenario, station)
    if a.scenario == "museum_freetext":  # imported only here: it reads llm/freetext_thoughts.json
        from llm import freetext as scn
    conds = [(p, {}) for p in POLICIES]
    if a.rehearse > 0:
        conds.insert(1, (f"parity/reh {a.rehearse:g}", dict(rehearse=a.rehearse)))
        conds.insert(4, (f"cascade/reh {a.rehearse:g}", dict(rehearse=a.rehearse)))
    for w in a.max_wait:
        kw = dict(max_wait=w, rehearse=a.rehearse) if a.rehearse > 0 else dict(max_wait=w)
        conds.insert(len(conds) - len(POLICIES) + 1, (f"parity/wait {w:g}" + (" reh" if a.rehearse > 0 else ""), kw))
    if a.risk:
        # risk charges with the value-aware model queue (pruned, stuck agents first) and a
        # calibration share sized by its value, at most SHARE
        risk = dict(bound="risk", alpha=a.risk[0], explore=a.risk[1], prune=True, cal_adapt=not a.fixed_share)
        conds.insert(1, (f"parity/risk {a.risk[0]:g}", risk))
        if a.rehearse > 0:
            conds.insert(2, (f"parity/risk {a.risk[0]:g} reh", dict(risk, rehearse=a.rehearse)))
        # the full method: risk charges, rehearsal and the first bounded hold if given; ACI and
        # the ablations are variants of it
        full, tag, at = dict(risk), "", 2
        if a.rehearse > 0:
            full["rehearse"], tag, at = a.rehearse, " reh", 3
        for w in a.max_wait:
            conds.insert(at, (f"parity/risk {a.risk[0]:g}{tag} wait {w:g}", dict(full, max_wait=w)))
            at += 1
        if a.max_wait:
            full["max_wait"] = a.max_wait[0]
            tag += f" wait {a.max_wait[0]:g}"
        if a.aci is not None:
            conds.insert(at, (f"parity/risk aci {a.aci:g}{tag}", dict(full, aci=a.aci, aci_mode=a.aci_mode)))
            at += 1
        if a.ablate:
            for lab, kw in (("no margin", dict(full, bound="plugin", novel=True)), ("no queue", dict(full, prune=False)),
                            ("self-sized cal", dict(full, cal_adapt=True)) if a.fixed_share else ("no self-cal", dict(full, cal_adapt=False))):
                conds.insert(at, (f"parity/risk {lab}{tag}", kw))
                at += 1
            conds.insert(at, (f"parity_nocap/risk{tag}", full))
        if a.spill:
            conds.insert(at, (f"parity/risk spill{tag}", dict(full, spill=True)))
        if a.debit:
            conds.insert(at, (f"parity/risk debit{tag}", dict(full, debit=True)))
        if a.wcp:
            wk = dict(spill=True, debit=True, wtau=a.wcp[0] or None, wdecay=a.wcp[1] if a.wcp[1] < 1 else None)
            conds.insert(at, (f"parity/risk wcp {a.wcp[0]:g} {a.wcp[1]:g}{tag}", dict(full, **wk)))
        if a.slack:
            conds.insert(at, (f"parity/risk vexp{tag}", dict(full, spill=True, debit=True, value="expected")))
            conds.insert(at, (f"parity/risk selfcal{tag}", dict(full, spill=True, debit=True, cal_adapt=True)))
        if a.spill and a.debit:
            conds.insert(at, (f"parity/risk spill debit{tag}", dict(full, spill=True, debit=True)))
        if a.strict:
            conds.insert(at, (f"parity/risk strict{tag}", dict(full, spill=True, debit=True, strict=True)))
            if a.wcp:
                conds.insert(at, (f"parity/risk strict wcp {a.wcp[0]:g} {a.wcp[1]:g}{tag}", dict(full, **wk, strict=True)))
                if a.strata:
                    conds.insert(at, (f"parity/risk strict wcp {a.wcp[0]:g} {a.wcp[1]:g} strata{tag}", dict(full, **wk, strict=True, strata=True)))
    if a.local and a.risk and a.strict:
        conds.insert(at, (f"parity/risk strict local{tag}", dict(full, spill=True, debit=True, strict=True, serve_local=True)))
    if a.count and a.risk and a.strict:
        for k in a.count:
            conds.append((f"parity/count {k} strict{tag}", dict(full, spill=True, debit=True, strict=True, count_cap=k, explore=0.0)))
    if a.adapt is not None and a.risk and a.strict:
        for k in a.adapt_cap:
            conds.append((f"parity/adapt {a.adapt:g} cap {k:g}{tag}", dict(full, spill=True, debit=True, strict=True, value="confidence",
                                                                           rev_aware=True, adapt=a.adapt, cap=k)))
    if a.visit and a.risk and a.strict:
        for v in a.visit:
            for vc in a.visit_cap:
                conds.append((f"parity/visit {v:g} {vc:g} strict{tag}", dict(full, spill=True, debit=True, strict=True,
                                                                                visit=(v, vc))))
    if a.oracle and a.risk:
        conds.append((f"parity/oracle strict{tag}", dict(full, spill=True, debit=True, strict=True, oracle=True, explore=0.0)))
    if a.oracle:
        conds.append(("cascade/oracle", dict(oracle=True)))
    if a.revise and a.rev_aware:
        for i, (name, kw) in enumerate(conds):
            if name.startswith(("parity/risk strict", "parity/count", "parity/visit")):
                conds[i] = (name, dict(kw, rev_aware=True if a.rev_aware == "charge" else "ledger"))
        conds.append(("cascade/rev-aware", dict(rev_aware=True)))
        if a.rehearse > 0:  # post hoc (round 20): C-rev with cascade's rehearsal share
            conds.append((f"cascade/rev-aware reh {a.rehearse:g}", dict(rev_aware=True, rehearse=a.rehearse)))
    if a.cascade_hold and a.max_wait:
        conds.append((f"cascade/wait {a.max_wait[0]:g}", dict(max_wait=a.max_wait[0])))
    if a.policies:
        conds = [c for c in conds if c[0] in a.policies]
    if a.novel:
        conds = [("parity/worst", dict(novel=True, bound="worst")),
                 ("parity/plugin", dict(novel=True, bound="plugin")),
                 ("parity/cp 0.10", dict(novel=True, bound="conformal", alpha=0.10)),
                 ("parity/cp 0.05", dict(novel=True, bound="conformal", alpha=0.05)),
                 ("parity/crc 0.05", dict(novel=True, bound="crc", delta=0.05, eta=0.25)),
                 ("parity/crc 0.20", dict(novel=True, bound="crc", delta=0.20, eta=0.50)),
                 ("parity/crc mean", dict(novel=True, bound="crc", delta=1.0, eta=0.25)),
                 ("view_lod", {}), ("round_robin", {})]
    # the call latencies are the station table's for the same model (same length of prompt), so
    # every scenario is served at one measured speed
    P = build_table(a.model, scn=None if scn is station else scn)[0]
    lat = build_table(a.model)[1] / a.speed
    if a.granular > 1:
        assert not a.order_free
        scn, P = granular(scn, a.granular), granular_table(P, a.granular)
    extra = {}
    if a.order_free:
        R = build_rotations(a.model, scn=None if scn is station else scn)[0]
        P, extra = R.mean(0), dict(rotations=R)
    for i, (name, kw) in enumerate(conds):
        conds[i] = (name, dict(kw, scenario=scn, surrogate=a.surrogate, cache=a.cache, fill=a.fill, tau=a.tau, **extra))
        if a.kernel != "dense":
            conds[i][1].update(kernel=a.kernel)
        if a.serve != "fwd" or a.prefetch:
            conds[i][1].update(serve=a.serve, prefetch=a.prefetch)
        if a.revise:
            conds[i][1].update(revise=a.revise)
    outk = OUTCOMES[a.scenario]
    rows_out, series = [], {}
    if a.menu:
        assert scn is station, "the small model is tabulated for the station only"
        small = build_table("qwen2.5:1.5b")
        conds = [("parity", {}), ("parity/7B+1.5B", dict(small=small)), ("view_lod", {}),
                 ("model_lod", dict(small=small)), ("round_robin", {})]
    print(f"model latency median {1e3 * np.median(lat):.0f} ms -> budget {0.9 / lat.mean():.2f} calls/s; "
          f"cap {a.cap} nats; {a.seconds // 60} simulated minutes; seeds {a.seeds}")
    for n in a.agents:
        ref = [Run(n, "reference", P, lat, seed=s, scenario=scn).run(a.seconds) for s in a.seeds]
        dec_rate = np.mean([r.stats["llm"] for r in ref]) / a.seconds
        rsum = [r.summary() for r in ref]
        if a.csv:
            for sd, r in zip(a.seeds, ref):
                series[f"reference|{n}|{sd}|ctx"] = r.ctx_count.astype(np.int32)
                if hasattr(r.st, "out_t"):
                    series[f"reference|{n}|{sd}|out_t"] = np.array(r.st.out_t, float)
                    series[f"reference|{n}|{sd}|at_alarm"] = np.array([r.st.at_alarm or 0])
        if "curve" in rsum[0]:
            for r in rsum:
                r["w1"] = 0.0
        if a.csv and a.scenario == "exits":  # round 22: the full model's crowd per seed, to compare with the human data
            rows_out += [dict(scenario=a.scenario, model=a.model, order_free=a.order_free, cap=a.cap, condition="reference",
                              n=n, seed=sd, **{k: v for k, v in r.items() if k not in ("curve", "policy", "n")})
                         for sd, r in zip(a.seeds, rsum)]
        ro = {k: np.nanmean([r[k] for r in rsum]) for k in outk}
        print(f"\nN = {n}: {dec_rate:.1f} decisions/s needed for every decision to be the model's "
              f"({100 * min(1.0, 0.9 / lat.mean() / dec_rate):.0f}% servable);  reference "
              + ", ".join(f"{k} {v:.0f}" for k, v in ro.items()))
        many = len(a.seeds) > 2
        print("  policy                    worst/cap  over-cap   drift/agent-h  steady  in view   model share  busy     waits/agent-h  forced  "
              + "  ".join(f"{k:>7s}" for k in outk) + "  coverage  overflow")
        runs = {}
        for name, kw in conds:
            pol = "view_lod" if name == "model_lod" else name.split("/")[0]
            rr = [Run(n, pol, P, lat, seed=s, **{"cap": a.cap, **kw}).run(a.seconds) for s in a.seeds]
            rs = [r.summary() for r in rr]
            if a.csv:
                for sd, r in zip(a.seeds, rr):
                    series[f"{name}|{n}|{sd}|kl"] = np.array(r.kl_t)
                    series[f"{name}|{n}|{sd}|agent_s"] = np.array(r.agent_s_t)
                    series[f"{name}|{n}|{sd}|ctx"] = r.ctx_count.astype(np.int32)
                    if r.looks:
                        series[f"{name}|{n}|{sd}|looks"] = np.array(r.looks, float)   # second, missed, level
                    if hasattr(r.st, "out_t"):
                        series[f"{name}|{n}|{sd}|out_t"] = np.array(r.st.out_t, float)
                        series[f"{name}|{n}|{sd}|at_alarm"] = np.array([r.st.at_alarm or 0])
            if "curve" in rs[0]:
                for r, r0 in zip(rs, rsum):
                    r["w1"] = evac_w1(r, r0)
            if a.csv:
                rows_out += [dict(scenario=a.scenario, model=a.model, order_free=a.order_free, cap=kw.get("cap", a.cap), condition=name,
                                  n=n, seed=sd, **{k: v for k, v in r.items() if k not in ("curve", "policy", "n")})
                             for sd, r in zip(a.seeds, rs)]
            runs[name] = rs
            m = lambda k: float(np.mean([r[k] for r in rs]))  # noqa: E731
            print(f"  {name:24s} {max(r['dmax'] for r in rs) / a.cap:8.2f}x {100 * m('over_cap_frac'):8.2f}% "
                  f"{m('kl_per_agent_h'):13.2f} {m('kl_steady_per_agent_h'):7.2f} {m('kl_view_per_agent_h'):9.2f} {m('llm_frac'):12.2f} {m('model_util'):8.2f} "
                  f"{m('stall_per_agent_h'):13.1f}  {m('forced_per_agent_h'):6.1f}  " + "  ".join(f"{np.nanmean([r[k] for r in rs]):7.0f}" for k in outk)
                  + f"  {100 * m('coverage'):6.1f}%  {100 * m('overflow_frac'):6.2f}%")
        if not many:
            continue
        print(f"  over {len(a.seeds)} seeds, mean +- 95% CI:  worst/cap | drift/agent-h | steady | in view | overflow % | "
              + " | ".join(outk))
        for name, rs in runs.items():
            cols = [ci([r["dmax"] / a.cap for r in rs]), ci([r["kl_per_agent_h"] for r in rs]),
                    ci([r["kl_steady_per_agent_h"] for r in rs]), ci([r["kl_view_per_agent_h"] for r in rs]),
                    ci([100 * r["overflow_frac"] for r in rs])] + [ci([r[k] for r in rs]) for k in outk]
            print(f"  {name:24s} " + " | ".join(f"{mu:6.2f} +- {h:4.2f}" for mu, h in cols))
        bname = a.base or conds[0][0]
        base = runs[bname]
        print(f"  {bname} minus each, paired (mean +- 95% CI, Wilcoxon p, seeds {bname} lower):")
        for name, rs in runs.items():
            if name == bname:
                continue
            parts = []
            keys = (("kl_per_agent_h", "drift"), ("kl_steady_per_agent_h", "steady"), ("kl_view_per_agent_h", "in view"), ("dmax", "worst"),
                    ("over_cap_frac", "over-cap"), ("overflow_frac", "overflow"))
            if "w1" in rs[0]:
                keys += (("w1", "evac W1"),)
            for key, lab in keys:
                mu, h, p, w = paired(base, rs, key)
                parts.append(f"{lab} {mu:+.2f} +- {h:.2f} (p {p:.3f}, {w}/{len(rs)})")
            print(f"    vs {name:22s} " + "; ".join(parts))
    if a.csv and rows_out:
        keys = sorted({k for r in rows_out for k in r})
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows_out)
        np.savez_compressed(a.csv.rsplit(".", 1)[0] + "_series.npz", **series)
        print(f"{len(rows_out)} runs written to {a.csv} (time series beside it)")

if __name__ == "__main__":
    main()
