"""Round 26 (STATE.md): two hosted Gemini models in the two-exit room against the 464 people of Bode et al. (2015).
The Gemini API gives these models no log-probabilities, so each context's answer law is estimated from samples at
temperature 1, the same number under each of the six rotations of the options (the order-free reference of round 22).
Only contexts a crowd reaches are sampled: first those the four open models' full crowds reached in round 22, then any
context the Gemini crowd reaches that is not sampled yet, until none is left. Run from cgvr/ with the key in the
environment (it is read from there and never written anywhere):
   set -a; . ./.env; set +a; .venv/bin/python bench/logs/aci/scripts/r26_gemini.py
Spend is computed from the API's own token counts at list prices; sampling stops before BUDGET_USD in all."""
import concurrent.futures as cf
import glob
import hashlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, ".")
from llm import exits, policy  # noqa: E402
from llm.schedule import Run  # noqa: E402

D = "bench/logs/ieee/r26"
MODELS = {"gemini-3.5-flash-lite": 5, "gemini-3.6-flash": 4, "gemma-4-31b-it": 4}  # samples per context and rotation
PRICE = {"gemini-3.5-flash-lite": (0.30, 2.50), "gemini-3.6-flash": (0.75, 3.75),  # USD per 1M tokens in, out (Dec 2026);
         "gemma-4-31b-it": (0.0, 0.0)}                                               # Gemma 4: free of charge
RPM = {"gemma-4-31b-it": 28}                     # the key's Tier 1 limit for Gemma 4 is 30 a minute (measured 2026-12-18)
_gate, _next = threading.Lock(), [0.0]
BUDGET_USD = 4.6                                                                     # under the 500 rupees allowed
SEEDS, N, SECONDS = list(range(240, 270)), 1000, 900
ANS = re.compile(r"^\W*([A-F])(?![A-Za-z])")                                         # "B", "B)", "**B**", "B." -> B
spec = importlib.util.spec_from_file_location("r22", "bench/logs/aci/scripts/r22_rules.py")
r22 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r22)                                                         # the humans, read as round 22 read them


def path(model):
    return f"{D}/{model}_exits_samples.npz"


def state(model):
    if os.path.exists(path(model)):
        z = np.load(path(model))
        return {k: z[k].copy() for k in ("counts", "other", "done", "tokens")}
    return dict(counts=np.zeros((exits.N_CTX, 6, 6), np.int64), other=np.zeros((exits.N_CTX, 6), np.int64),
                done=np.zeros(exits.N_CTX, bool), tokens=np.zeros(2, np.int64))


def save(model, s):
    np.savez(path(model) + ".tmp.npz", **s, model=model, samples_per_rotation=MODELS[model])
    os.replace(path(model) + ".tmp.npz", path(model))


def spent():
    return sum(PRICE[m][0] * s["tokens"][0] / 1e6 + PRICE[m][1] * s["tokens"][1] / 1e6 for m, s in ((m, state(m)) for m in MODELS))


def pace(model):
    """Space request starts at 60/RPM s for a model with a per-minute limit, whatever the number of threads."""
    if model in RPM:
        with _gate:
            t = max(time.monotonic(), _next[0])
            _next[0] = t + 60 / RPM[model]
        time.sleep(max(0.0, t - time.monotonic()))


def ask(model, c, rot, i):
    """One sampled answer: (action or -1 for anything but a letter, input tokens, output tokens incl. thinking)."""
    seed = int(hashlib.sha1(f"{model}|{c}|{rot}|{i}".encode()).hexdigest()[:7], 16)
    body = {"contents": [{"role": "user", "parts": [{"text": exits.prompt(c, rot)}]}],
            "generationConfig": {"temperature": 1.0, "topP": 1.0, "maxOutputTokens": 8, "seed": seed,
                                 "thinkingConfig": {"thinkingLevel": "minimal"}}}
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    for attempt in range(8):
        pace(model)
        try:
            out = json.loads(urllib.request.urlopen(req, timeout=60).read())
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"{model}: HTTP {e.code} {e.read()[:200]!r}")
        except OSError:                                   # URLError, timeouts and dropped connections: retry
            pass
        time.sleep(min(60, 2 ** attempt))
    else:
        return None
    u = out.get("usageMetadata", {})
    cand = (out.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    m = ANS.match(text)
    a = (policy.LETTERS.index(m.group(1)) + rot) % policy.N_ACT if m else -1
    return a, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)


def sample(model, ctxs):
    s, k = state(model), MODELS[model]
    # only the answers still missing: a request that failed after its retries (e.g. a daily quota) is asked again on a rerun
    have = s["counts"].sum(2) + s["other"]
    jobs = [(int(c), rot, i) for c in ctxs for rot in range(6) for i in range(int(have[c, rot]), k)]
    print(f"{model}: {len(jobs)} requests for {len(jobs) // (6 * k)} contexts; spent so far ${spent():.3f}", flush=True)
    with cf.ThreadPoolExecutor(16) as ex:
        futs = {ex.submit(ask, model, *j): j for j in jobs}
        for n, f in enumerate(cf.as_completed(futs), 1):
            r, (c, rot, _) = f.result(), futs[f]
            if r is not None:
                a, tin, tout = r
                if a >= 0:
                    s["counts"][c, rot, a] += 1
                else:
                    s["other"][c, rot] += 1
                s["tokens"] += (tin, tout)
                if s["counts"][c].sum() + s["other"][c].sum() == 6 * k:
                    s["done"][c] = True
            if n % 500 == 0 or n == len(jobs):
                save(model, s)
                cost = spent()
                print(f"  {n}/{len(jobs)}  ${cost:.3f}", flush=True)
                if cost > BUDGET_USD:
                    for g in futs:
                        g.cancel()
                    save(model, s)
                    sys.exit(f"budget reached (${cost:.2f}); stopped")
    save(model, s)


def table(s):
    """The order-free estimate: mean over rotations of each rotation's letter shares, floored as every table is."""
    let = s["counts"].sum(2, keepdims=True)
    per = np.where(let > 0, s["counts"] / np.maximum(let, 1), np.nan)
    P = np.nanmean(np.where(let > 0, per, np.nan), axis=1)
    P = np.where(np.isnan(P) | ~s["done"][:, None], 1.0 / policy.N_ACT, P)
    P = np.maximum(P, policy.FLOOR)
    return P / P.sum(1, keepdims=True)


def crowd(P):
    runs = [Run(N, "reference", P, np.full(50, 1.0), seed=sd, scenario=exits) for sd in SEEDS]
    for r in runs:
        r.run(SECONDS)
    seen = np.logical_or.reduce([r.ctx_count > 0 for r in runs])
    sm = [r.summary() for r in runs]
    p = np.array([[s[f"short_c{j}"] / max(s[f"n_c{j}"], 1) for j in range(8)] for s in sm])
    ch = np.array([[s[f"change_c{j}"] / max(s[f"n_c{j}"], 1) for j in range(8)] for s in sm])
    return seen, p, ch, np.array([s["t_out"] for s in sm])


def main():
    os.makedirs(D, exist_ok=True)
    first = np.zeros(exits.N_CTX, bool)
    for f in glob.glob("bench/logs/ieee/r22/*_series.npz"):
        z = np.load(f)
        for key in z.files:
            if key.startswith("reference|") and key.endswith("|ctx"):
                first |= z[key] > 0
    which = sys.argv[1:] or list(MODELS)                                              # a rerun may name its models
    assert all(m in MODELS for m in which), which
    out = json.load(open(f"{D}/summary.json")) if os.path.exists(f"{D}/summary.json") else {}
    _, pu, _, _ = crowd(np.full((exits.N_CTX, policy.N_ACT), 1.0 / policy.N_ACT))      # a crowd that answers at random
    out["uniform"] = dict(route_gap=float(np.abs(pu - r22.HP).mean(1).mean()), share=pu.mean(0).tolist())
    print("uniform answers: route gap to humans", round(out["uniform"]["route_gap"], 3), flush=True)
    for model in which:
        need = first
        for it in range(8):
            sample(model, np.flatnonzero(need))
            s = state(model)
            seen, p, ch, t_out = crowd(table(s))
            new = seen & ~s["done"]
            print(f"{model}: pass {it}, {int(s['done'].sum())} contexts sampled, the crowd reached {int(new.sum())} more", flush=True)
            if not new.any():
                break
            need = new
        let = s["counts"].sum((1, 2))
        mass = let[s["done"]] / (let[s["done"]] + s["other"][s["done"]].sum(1))
        eff = lambda q: {f: float(q[[j for j in range(8) if j & b]].mean() - q[[j for j in range(8) if not j & b]].mean())  # noqa: E731
                         for f, b in (("S", 4), ("W", 2), ("M", 1))}
        gap = np.abs(p - r22.HP).mean(1)
        out[model] = dict(contexts=int(s["done"].sum()), letter_mass_median=float(np.median(mass)), share=p.mean(0).tolist(),
                          route_gap=float(gap.mean()), route_gap_sd=float(gap.std()), effects=eff(p.mean(0)),
                          change=float(ch.mean()), change_gap=float(np.abs(ch - r22.HC).mean(1).mean()), t_out=float(t_out.mean()))
        print(model, json.dumps(out[model]), flush=True)
    print("humans", json.dumps(dict(share=r22.HP.tolist(), effects={f: float(r22.HP[[j for j in range(8) if j & b]].mean()
                                                                              - r22.HP[[j for j in range(8) if not j & b]].mean())
                                                                    for f, b in (("S", 4), ("W", 2), ("M", 1))},
                                    change=float(r22.HC.mean()))))
    for model in which:
        g, u = out[model]["route_gap"], out["uniform"]["route_gap"]
        print(f"G1 {model}: route gap to humans {g:.3f} >= 0.10: {'HOLDS' if g >= 0.10 else 'FAILS'}")
        print(f"G2 {model}: route gap {g:.3f} below the random-answer crowd's {u:.3f}: {'HOLDS' if g < u else 'FAILS'}")
    print(f"spent ${spent():.3f}")
    json.dump(out, open(f"{D}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
