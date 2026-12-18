"""Batched serving and full precision on a data-centre GPU (Colab A100), for the paper's computational account.

In a Colab cell, with an A100 runtime (and, for Llama, Gemma and Mistral, an HF_TOKEN secret whose account has accepted
their licences):
    import os; from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")        # skip for Qwen only
    !git clone -q https://github.com/chhavi-pareek/cgvr && pip -q install vllm
    !python cgvr/bench/logs/aci/scripts/gpu_colab.py          # then download /content/gpu_out.zip

For each model, in its own process: (1) throughput of vLLM in bf16 with our prompts, one call at a time and in batches of
8-2048 distinct museum contexts; (2) the full answer table of the three memory scenarios in bf16, compared with the
laptop's 4-bit tables (llm/tables). Prompts are rendered exactly as Ollama rendered them on the laptop (one user message,
Ollama's template and default system prompt); prefix caching is off so that no timing reuses an earlier prompt.

Round 21, in the same runtime afterwards (models already downloaded):
    !cd cgvr && git pull -q && python bench/logs/aci/scripts/gpu_colab.py freetext   # then download /content/freetext_out.zip
builds the bf16 answer table of the free-text museum (llm/freetext.py, 165,888 contexts) for each model, prefix caching on.
Round 22: `gpu_colab.py exits` builds the two-exit room's tables (llm/exits.py) under all six rotations of the options,
then download /content/exits_out.zip.
Round 23 (notebooks/r23_bigger_model.ipynb): `gpu_colab.py big` times single calls of Qwen2.5-32B and Qwen2.5-7B, both
AWQ 4-bit, and builds Qwen2.5-32B's answer tables (base station and the three memory scenarios); download /content/big_out.zip.
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
OUT = "/content/gpu_out" if os.path.isdir("/content") else os.path.join(ROOT, "bench", "logs", "ieee", "gpu")
MODELS = {"qwen2.5:7b": "Qwen/Qwen2.5-7B-Instruct", "mistral:7b": "mistralai/Mistral-7B-Instruct-v0.3",
          "llama3.1:8b": "meta-llama/Llama-3.1-8B-Instruct", "gemma2:9b": "google/gemma-2-9b-it"}
BATCHES = (8, 32, 128, 512, 2048)
BIG = {"qwen2.5:7b-awq": "Qwen/Qwen2.5-7B-Instruct-AWQ", "qwen2.5:32b": "Qwen/Qwen2.5-32B-Instruct-AWQ"}


def load(model, prefix_caching):
    """vLLM in bf16. Mistral is loaded in its Hugging Face format: vLLM's default for it, mistral_common, reads "[INST]" in a
    prompt string as plain text, where Ollama read it as the control token (a first run gave TV 0.59 against the laptop)."""
    from vllm import LLM
    kw = dict(tokenizer_mode="hf", config_format="hf", load_format="safetensors") if model.startswith("mistral") else {}
    llm = LLM(model=MODELS[model], dtype="bfloat16", max_model_len=2048, enable_prefix_caching=prefix_caching,
              gpu_memory_utilization=0.85, seed=0, **kw)
    ids = llm.get_tokenizer().encode(render(model, "Hello."))
    print(model, "prompt tokens", ids[:4], "...", ids[-4:], flush=True)
    if model.startswith("mistral"):  # BOS, [INST] ... [/INST] as single control tokens, as Ollama sent them
        assert ids[:2] == [1, 3] and ids[-1] == 4, ids
    return llm


def render(model, text):
    """The prompt string Ollama 0.20.3 built for one user message (the tokenizer adds BOS where the model has one)."""
    if model.startswith("qwen"):
        return ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
    if model.startswith("llama"):
        return f"<|start_header_id|>user<|end_header_id|>\n\n{text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    if model.startswith("gemma"):
        return f"<start_of_turn>user\n{text}<end_of_turn>\n<start_of_turn>model\n"
    return f"[INST] {text}[/INST]"


def one(model):
    import numpy as np
    import torch
    import vllm
    from vllm import SamplingParams

    from llm import airport_mem, museum_mem, policy, station_mem
    llm = load(model, False)
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)

    def dists(outs):
        return np.array([policy.letter_dist(((v.decoded_token, v.logprob) for v in o.outputs[0].logprobs[0].values()))[0]
                         for o in outs])

    rng = np.random.default_rng(0)
    order = rng.permutation(museum_mem.N_CTX)
    pr = [render(model, museum_mem.prompt(int(c))) for c in order]
    llm.generate(pr[:4], sp, use_tqdm=False)                                    # warm-up
    res = {"model": model, "hf": MODELS[model], "gpu": torch.cuda.get_device_name(0), "vllm": vllm.__version__,
           "torch": torch.__version__, "timing": []}
    t0, k = time.perf_counter(), 64                                              # one call at a time
    for p in pr[4:4 + k]:
        llm.generate([p], sp, use_tqdm=False)
    dt = time.perf_counter() - t0
    res["timing"].append({"batch": 1, "calls": k, "seconds": dt, "calls_per_s": k / dt})
    at = 4 + k
    for b in BATCHES:                                                            # distinct contexts in every batch
        t0 = time.perf_counter()
        llm.generate(pr[at:at + b], sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        res["timing"].append({"batch": b, "calls": b, "seconds": dt, "calls_per_s": b / dt})
        at += b
    print(model, [(t["batch"], round(t["calls_per_s"], 1)) for t in res["timing"]], flush=True)
    res["tables"] = {}
    for name, scn in (("station_mem", station_mem), ("museum_mem", museum_mem), ("airport_mem", airport_mem)):
        t0 = time.perf_counter()
        P = dists(llm.generate([render(model, scn.prompt(c)) for c in range(scn.N_CTX)], sp, use_tqdm=False))
        Q = np.load(policy.table_path(model, scn))["P"]
        tv = 0.5 * np.abs(P - Q).sum(1)
        np.save(os.path.join(OUT, f"{model.replace(':', '_')}_{name}_bf16.npy"), P)
        res["tables"][name] = {"contexts": int(len(P)), "seconds": time.perf_counter() - t0, "tv_mean": float(tv.mean()),
                               "tv_p99": float(np.quantile(tv, 0.99)), "tv_max": float(tv.max()),
                               "same_top": float((P.argmax(1) == Q.argmax(1)).mean())}
        print(model, name, {k: round(v, 4) for k, v in res["tables"][name].items()}, flush=True)
    json.dump(res, open(os.path.join(OUT, f"{model.replace(':', '_')}.json"), "w"), indent=1)


def freetext(model):
    """The free-text museum's table in bf16, in chunks saved as they finish (a lost runtime resumes from the last one)."""
    import numpy as np
    from vllm import SamplingParams

    from llm import freetext as scn
    from llm import policy
    out = os.path.join(FT_OUT, f"{model.replace(':', '_')}_museum_freetext_bf16")
    llm = load(model, True)
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    P, mass, k, t0 = np.zeros((scn.N_CTX, policy.N_ACT)), np.zeros(scn.N_CTX), 16384, time.perf_counter()
    for a in range(0, scn.N_CTX, k):
        part = f"{out}_{a}.npz"
        if os.path.exists(part):
            z = np.load(part); P[a:a + k], mass[a:a + k] = z["P"], z["mass"]; continue
        outs = llm.generate([render(model, scn.prompt(c)) for c in range(a, min(a + k, scn.N_CTX))], sp, use_tqdm=False)
        d = [policy.letter_dist(((v.decoded_token, v.logprob) for v in o.outputs[0].logprobs[0].values())) for o in outs]
        P[a:a + len(d)], mass[a:a + len(d)] = [x[0] for x in d], [x[1] for x in d]
        np.savez(part, P=P[a:a + len(d)], mass=mass[a:a + len(d)])
        print(model, f"{a + len(d)}/{scn.N_CTX}", f"{time.perf_counter() - t0:.0f} s", flush=True)
    np.savez(out + ".npz", P=P, letter_mass=mass, model=model, hf=MODELS[model], seconds=time.perf_counter() - t0,
             first_prompt=scn.prompt(0), last_prompt=scn.prompt(scn.N_CTX - 1))
    for a in range(0, scn.N_CTX, k):
        if os.path.exists(f"{out}_{a}.npz"):
            os.remove(f"{out}_{a}.npz")
    print(model, "free-text table done; letter mass min", round(float(mass.min()), 3), flush=True)


def exits(model):
    """The two-exit room's bf16 tables, one per rotation of the options (the order-free reference is their mean)."""
    import numpy as np
    from vllm import SamplingParams

    from llm import exits as scn
    from llm import policy
    llm = load(model, True)
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    for rot in range(policy.N_ACT):
        outs = llm.generate([render(model, scn.prompt(c, rot)) for c in range(scn.N_CTX)], sp, use_tqdm=False)
        d = [policy.letter_dist(((v.decoded_token, v.logprob) for v in o.outputs[0].logprobs[0].values()), rot) for o in outs]
        np.savez(os.path.join(EX_OUT, f"{model.replace(':', '_')}_exits_rot{rot}_bf16.npz"), P=np.array([x[0] for x in d]),
                 letter_mass=np.array([x[1] for x in d]), model=model, hf=MODELS[model], rot=rot,
                 first_prompt=scn.prompt(0, rot), last_prompt=scn.prompt(scn.N_CTX - 1, rot))
    print(model, "exits tables done", flush=True)


FT_OUT = OUT.replace("gpu_out", "freetext_out") if os.path.isdir("/content") else os.path.join(ROOT, "bench", "logs", "ieee", "r21", "gpu")
EX_OUT = OUT.replace("gpu_out", "exits_out") if os.path.isdir("/content") else os.path.join(ROOT, "bench", "logs", "ieee", "r22", "gpu")
BIG_OUT = OUT.replace("gpu_out", "big_out") if os.path.isdir("/content") else os.path.join(ROOT, "bench", "logs", "ieee", "r23", "gpu")


def big(model):
    """Round 23: single-call latency on museum prompts (the 32B/7B ratio sets the larger model's speed), then, for the
    32B model only, the answer tables of the base station (the runs read its latency column) and the three memory
    scenarios, with each context's letter mass. AWQ runs in float16, its checkpoints' dtype."""
    import numpy as np
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    from llm import airport_mem, museum_mem, policy, station_mem
    tag = model.replace(":", "_")
    llm = LLM(model=BIG[model], dtype="auto", max_model_len=2048, enable_prefix_caching=False,
              gpu_memory_utilization=0.85, seed=0)
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    order = np.random.default_rng(0).permutation(museum_mem.N_CTX)
    pr = [render(model, museum_mem.prompt(int(c))) for c in order[:68]]
    llm.generate(pr[:4], sp, use_tqdm=False)                                    # warm-up
    lat = []
    for p in pr[4:]:                                                             # one call at a time
        t0 = time.perf_counter()
        llm.generate([p], sp, use_tqdm=False)
        lat.append(time.perf_counter() - t0)
    res = {"model": model, "hf": BIG[model], "gpu": torch.cuda.get_device_name(0), "vllm": vllm.__version__,
           "torch": torch.__version__, "single_call_s": lat, "tables": {}}
    print(model, f"single call median {1e3 * np.median(lat):.1f} ms", flush=True)
    for name, scn in ((("station", None), ("station_mem", station_mem), ("museum_mem", museum_mem),
                       ("airport_mem", airport_mem)) if model == "qwen2.5:32b" else ()):
        pf, n = (policy.prompt, policy.N_CTX) if scn is None else (scn.prompt, scn.N_CTX)
        t0 = time.perf_counter()
        outs = llm.generate([render(model, pf(c)) for c in range(n)], sp, use_tqdm=False)
        d = [policy.letter_dist(((v.decoded_token, v.logprob) for v in o.outputs[0].logprobs[0].values())) for o in outs]
        P, mass = np.array([x[0] for x in d]), np.array([x[1] for x in d])
        np.savez(os.path.join(BIG_OUT, f"{tag}_{name}.npz"), P=P, letter_mass=mass, model=model, hf=BIG[model],
                 seconds=time.perf_counter() - t0, first_prompt=pf(0), last_prompt=pf(n - 1))
        res["tables"][name] = {"contexts": n, "seconds": time.perf_counter() - t0, "letter_mass_mean": float(mass.mean())}
        print(model, name, res["tables"][name], flush=True)
    json.dump(res, open(os.path.join(BIG_OUT, f"{tag}.json"), "w"), indent=1)


def main(mode=None):
    out = {None: OUT, "freetext": FT_OUT, "exits": EX_OUT, "big": BIG_OUT}[mode]
    os.makedirs(out, exist_ok=True)
    for model in (BIG if mode == "big" else MODELS):
        tag = model.replace(':', '_')
        done = {None: f"{tag}.json", "freetext": f"{tag}_museum_freetext_bf16.npz", "exits": f"{tag}_exits_rot5_bf16.npz",
                "big": f"{tag}.json"}[mode]
        if os.path.exists(os.path.join(out, done)):
            continue
        r = subprocess.run([sys.executable, os.path.abspath(__file__)] + ([mode] if mode else []) + [model])  # a fresh process frees the GPU
        if r.returncode:
            print(f"{model}: failed (exit {r.returncode}); gated models need HF_TOKEN and an accepted licence", flush=True)
    if os.path.isdir("/content"):
        z = f"/content/{os.path.basename(out)}.zip"
        subprocess.run(["zip", "-qrj", z, out])
        print("download", z)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] in (["freetext"], ["exits"], ["big"]):
        {"freetext": freetext, "exits": exits, "big": big}[args[0]](args[1]) if len(args) > 1 else main(args[0])
    else:
        one(args[0]) if args else main()
