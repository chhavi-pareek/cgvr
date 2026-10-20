"""Reviewer check (2026-10-20): does a live call reproduce the tabulated answer? For each model and memory scenario,
re-ask the model at 100 random contexts (fixed seed) and compare with the table; also record the call latency.
One model at a time.   PYTHONPATH=. .venv/bin/python bench/logs/aci/scripts/live_check.py -> bench/logs/ieee/live/live_check.csv"""
import csv, subprocess
import numpy as np
from llm import airport_mem, museum_mem, station_mem
import os
from llm.policy import ask, build_table, kl, table_path

MODELS = ["qwen2.5:7b", "llama3.1:8b", "gemma2:9b", "mistral:7b"]
rows = []
for model in MODELS:
    for name, scn in (("station_mem", station_mem), ("museum_mem", museum_mem), ("airport_mem", airport_mem)):
        assert os.path.exists(table_path(model, scn)), (model, name)   # never build a table here
        P, lat = build_table(model, scn=scn)
        cs = np.random.default_rng(7).choice(scn.N_CTX, 100, replace=False)
        ask(int(cs[0]), model, scn=scn)                       # load the model before timing
        for c in cs:
            p, dt = ask(int(c), model, scn=scn)
            rows.append(dict(model=model, scenario=name, ctx=int(c), tv=0.5 * np.abs(p - P[c]).sum(), maxdiff=np.abs(p - P[c]).max(),
                             kl_tab_live=float(kl(P[c], p)[0]), same_top=int(p.argmax() == P[c].argmax()), live_s=dt, table_s=lat[c]))
        r = [x for x in rows if x["model"] == model and x["scenario"] == name]
        print(model, name, f"max TV {max(x['tv'] for x in r):.2e}, identical {sum(x['maxdiff'] == 0 for x in r)}/100, "
              f"same top {sum(x['same_top'] for x in r)}/100, live median {np.median([x['live_s'] for x in r]):.2f} s "
              f"vs table {np.median([x['table_s'] for x in r]):.2f} s", flush=True)
    subprocess.run(["ollama", "stop", model])
with open("bench/logs/ieee/live/live_check.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("live check done")
