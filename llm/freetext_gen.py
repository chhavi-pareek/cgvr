"""Free-text thoughts for the museum (round 21): each of the eight memory states rewritten as first-person thoughts in the
visitor's own words, 8 by each of the four models (32 per state), so that no one model's style sets the wording.
    python -m llm.freetext_gen        # writes llm/freetext_thoughts.json (Ollama on localhost, fixed seeds)
"""
import json
import os
import re
import urllib.request

from .museum_mem import MEMORY

MODELS = ("qwen2.5:7b", "gemma2:9b", "llama3.1:8b", "mistral:7b")
PER_MODEL = 8
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "freetext_thoughts.json")
ASK = ("A visitor in a large museum has this on their mind: \"{}\"\n"
       "Write 12 different thoughts this visitor might have about it, each one sentence in the first person, the way they "
       "would think it. Every thought must mean the same thing, but use your own words, and you may add small personal "
       "details such as a name, an object or a feeling. Do not mention fire, alarms, smoke or exits unless the original "
       "does. One thought per line, no numbering, no quotation marks.")


def ask(model, text, seed):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "stream": False,
            "options": {"temperature": 0.9, "seed": seed, "num_predict": 700}}
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]


def lines(text):
    out = []
    for ln in text.split("\n"):
        s = re.sub(r"^\s*(\d+[.)]|[-*\u2022])\s*", "", ln).strip().strip('"\u201c\u201d').strip()
        if 15 <= len(s) <= 220 and not s.endswith(":"):
            out.append(s)
    return out


def main():
    thoughts = {}
    for m, mem in enumerate(MEMORY):
        got = []
        for k, model in enumerate(MODELS):
            seen = {g.lower() for g in got}
            new = [s for s in lines(ask(model, ASK.format(mem), seed=1000 * m + k)) if s.lower() not in seen]
            assert len(new) >= PER_MODEL, (model, mem, new)
            got += new[:PER_MODEL]
            print(m, model, len(new), new[0], flush=True)
        thoughts[mem] = got
    json.dump(thoughts, open(OUT, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
