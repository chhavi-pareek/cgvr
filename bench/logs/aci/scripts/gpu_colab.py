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
    from vllm import LLM, SamplingParams

    from llm import airport_mem, museum_mem, policy, station_mem
    llm = LLM(model=MODELS[model], dtype="bfloat16", max_model_len=2048, enable_prefix_caching=False,
              gpu_memory_utilization=0.85, seed=0)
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


def main():
    os.makedirs(OUT, exist_ok=True)
    for model in MODELS:
        if os.path.exists(os.path.join(OUT, f"{model.replace(':', '_')}.json")):
            continue
        r = subprocess.run([sys.executable, os.path.abspath(__file__), model])  # a fresh process frees the GPU
        if r.returncode:
            print(f"{model}: failed (exit {r.returncode}); gated models need HF_TOKEN and an accepted licence", flush=True)
    if os.path.isdir("/content"):
        subprocess.run(["zip", "-qrj", "/content/gpu_out.zip", OUT])
        print("download /content/gpu_out.zip")


if __name__ == "__main__":
    one(sys.argv[1]) if len(sys.argv) > 1 else main()
