<p align="center">
  <img src="docs/img/banner.png" alt="PARITY: nobody drifts unnoticed. Drift-capped crowds, driven by language models or rendered in real time." width="100%">
</p>

<h3 align="center">Energy-Frugal LLM Agent Crowds:<br>Reusing Replies and Capping Per-Agent Drift</h3>

<p align="center">
  Chhavi Pareek · Hitarth Mehra · Chetan M Patil · Hemavathy R<br>
  <sub>Department of Computer Science and Engineering, RV College of Engineering, Bengaluru</sub>
</p>

<p align="center">
  <b>Accepted at GreenTechCom 2027</b> · 1st International Conference on Green Energy, Computing, and Communications
</p>

<p align="center">
  <a href="https://youtu.be/ryO4jXtrnhI"><b>Demo video</b></a> &nbsp;·&nbsp;
  <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#reproduce-the-paper"><b>Reproduce</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Cite</b></a>
</p>

---

A simulated crowd of thousands cannot give everyone full detail. Most people have to run on cheap
stand-ins, and stand-ins slowly **drift** from what the full simulation, or the language model, would
have done. Most systems never check how far, least of all for the people nobody is watching.

PARITY keeps an error account for every person. It spends a fixed budget where it matters most, and
steps in when anyone's drift is about to pass a set cap, on screen or off.

<p align="center">
  <a href="https://youtu.be/ryO4jXtrnhI"><img src="docs/img/demo.webp" alt="Two copies of one crowd. On the left, the MassLOD-style baseline turns red as people drift past the cap. On the right, PARITY's crowd stays blue, with green flashes where it repairs people." width="92%"></a>
</p>
<p align="center">
  <sub>The same 6,000 people under a MassLOD-style baseline (left) and PARITY (right), with the same compute budget.<br>
  Red is past the cap; a green flash is a repair. <b>Click for the full demo (1 min 26 s).</b></sub>
</p>

## Inside the demo

<table>
  <tr>
    <td width="50%"><img src="docs/img/inspect.jpg" alt="The inspector panel showing one tagged person in both crowds"></td>
    <td width="50%"><img src="docs/img/look_away.jpg" alt="PARITY's crowd flashing green with repairs as the camera returns"></td>
  </tr>
  <tr>
    <td><b>Inspect anyone.</b> Click a person to see what each method spends on them, and how far they have drifted.</td>
    <td><b>Look away, then come back.</b> The baseline's person kept drifting. PARITY's was repaired while nobody was watching.</td>
  </tr>
  <tr>
    <td><img src="docs/img/meter_off.jpg" alt="With the error ledger off, parts of PARITY's crowd turn red"></td>
    <td><img src="docs/img/decides.jpg" alt="Both crowds coloured by body detail, with a plot of the time PARITY gives each person"></td>
  </tr>
  <tr>
    <td><b>Switch the ledger off.</b> On a tight budget, PARITY's crowd starts turning red too. Switch it on and the repairs begin.</td>
    <td><b>Watch it decide.</b> Colour is the body detail each person gets. Drag the budget and the whole crowd re-plans.</td>
  </tr>
</table>

## How it works

The same idea runs in two places: rationing **calls to a language model** (the paper), and rationing
**milliseconds per frame** (the demo).

### Crowds driven by a language model

A crowd of 2,000 would need 7 to 15 seconds of model time per simulated second on our laptop. So a small
surrogate makes most choices, and the paper gets more out of each call in two ways.

```mermaid
%%{init: {"flowchart": {"rankSpacing": 26, "nodeSpacing": 60, "wrappingWidth": 320}}}%%
flowchart TD
  B("An agent must choose.<br/>Has the model already answered this?")
  B -- no --> C("Would the surrogate stay under the cap?")
  B -- yes --> G["Use the model's answer"]
  C -- yes --> S["Act now, open to revision"]
  C -- no --> W["Wait for the model"]
  S -. "asked when budget allows" .-> M["Local LLM"]
  W --> M
  M -- "one reply corrects many agents" --> G
  classDef model fill:#3E8BE4,stroke:#1F5FA8,color:#ffffff
  classDef fix fill:#45E0A0,stroke:#1E9A68,color:#06281a
  class M model
  class S,W fix
```

- **Speculative revision.** A surrogate's choice takes effect at once. If the model later answers the same
  situation, the choice is kept or resampled so that it follows the model's distribution exactly.
- **The PARITY ledger.** Every agent is charged for its estimated drift. A choice that would pass the cap
  waits for the model.

### Crowds rendered in real time

Every frame, PARITY picks a level of detail for each person on four axes. It solves a knapsack under two
budgets at once: frame time for the crowd, and the drift cap for each person.

| Axis | Full | | | Cheapest |
|---|---|---|---|---|
| Behaviour | 16-d latent | 8-d latent | 4-d latent | surrogate |
| Navigation | ORCA, 10 neighbours | ORCA, 4 neighbours | separation | none |
| Animation | 12 joints | 8 joints | 3 joints | frozen |
| Geometry | full mesh | reduced mesh | minimal mesh | impostor |

Costs are timed on the running machine, never written in by hand. Goals, routes and queue places are always
simulated, so they are never traded away.

<details>
<summary><b>Three scenes</b>, baseline on the left and PARITY on the right; orange rings mark drifted people</summary>
<br>

| Open plaza | Transit hub | Corridor with a bottleneck |
|---|---|---|
| ![Plaza](docs/img/plaza.jpg) | ![Transit hub](docs/img/hub.jpg) | ![Corridor](docs/img/corridor.jpg) |

</details>

## Results

### The paper: language-model crowds

**Revision saves about 30% of the calls.** It lowered average drift for all five schedulers in all 24 settings
(four 7–9B models, three scenarios, two crowd sizes, 30 seeds each).

**With revision, PARITY needs under half the calls in the museum, and its agents spend the least time past the cap.**

<p align="center">
  <img src="docs/img/results.png" alt="Left: calls needed to match the best standard scheduler's drift. PARITY needs 47, 46 and 107 percent in the Qwen museum, Gemma museum and Qwen airport; the revision-aware cascade needs 38, 67 and 63 percent. Right: share of time over the cap in the Gemma museum. PARITY 0.16 percent, others 0.35 to 1.69 percent." width="96%">
</p>

**The scheduler is almost free.** A model call used 15–20 J on our laptop; a PARITY decision used 0.53 mJ.

**Where it does not help.** In the airport, where plans change without warning, PARITY saved no calls. Its
agents also wait: 16–19 s per agent-hour in the Gemma museum. If only the crowd's average matters, the
revision-aware cascade is the better choice: it had lower average drift in 20 of the 24 settings. Drift has to
be predicted here, so the cap is occasionally passed.

### The demo: real-time crowds

Measured with 8,000 people on an Apple M4 unless stated.

| | MassLOD-style baseline | PARITY |
|---|:--:|:--:|
| Worst person's drift, as a multiple of the cap | 4.2 to 6.1× | **at most 0.99×** |
| Extra people out after 10 minutes of evacuation, against full simulation | +66 to +71% | **+4 to +5%** |
| Door flow in a 260-person corridor, against full simulation | +42 to +59% | **−8 to −19%** |

- **Picture quality:** no better than the baseline at its own frame time of about 7 ms. With 10–20 ms, PARITY
  reaches quality that no baseline setting we tried does.
- **Calibration:** PARITY's walking and gate rates come from one full-simulation run.
- **Scale:** on a Tesla T4, the CUDA allocator makes the same choices as the serial one, 23× faster at 10,000
  people and 106× faster at 100,000.
- **Correctness:** the C# engine port matched the Python reference on all 158,560 decisions checked.

[`STATE.md`](STATE.md) is the full research log, including the predictions made before each run and the ones
that failed.

## Quick start

```bash
git clone https://github.com/chhavi-pareek/cgvr.git && cd cgvr
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy numba matplotlib pytest      # latent/ also needs torch and sentence-transformers

pytest -q tests/                                     # test suite, about 5 minutes
```

We used Python 3.14.

**The Unity demo.** The repository holds the project's `Assets/` only. Create an empty Unity 6 project (built-in
render pipeline), point the script at it, then open it and press Play:

```bash
export PARITY_UNITY_PROJECT=/path/to/project
export PARITY_UNITY_BIN=/path/to/Unity               # the editor binary
bash tools/sync_unity.sh --smoke                     # copy the assets, compile, run the smoke test
```

| Key | Action |
|---|---|
| `N` / `B` | next / previous chapter of the guided tour |
| `F` | fly with `WASD`, `Q` / `E` and right-drag; again to return to orbit |
| click, `1`, `2` | inspect a person, go to them, look away |
| `L` | error ledger on / off |
| `C` | colour by clothing, drift or detail |

## Reproduce the paper

The models' recorded answers are in [`llm/tables/`](llm/tables), so no language model is needed. This compares
PARITY with two other schedulers in the Gemma museum, on two of the paper's 30 seeds, in about 10 seconds:

```bash
python -m bench.llm_agents --scenario museum_mem --model gemma2:9b --agents 1000 --seconds 900 --seeds 30 31 \
  --cache --fill --fixed-share --risk 0.2 0.5 --rehearse 0.2 --max-wait 30 --strict --kernel factored \
  --prefetch 30 60 120 --revise 60 --rev-aware charge \
  --policies "parity/risk strict reh wait 30" round_robin cascade/rev-aware
```

| For | Change |
|---|---|
| Other scenarios | `--scenario` `station_mem` (with `--seconds 1800`), `museum_mem`, `airport_mem` |
| Other models | `--model` `qwen2.5:7b`, `gemma2:9b`, `mistral:7b`, `llama3.1:8b` |
| The full runs | `--agents 1000 2000 --seeds $(seq 30 59)` |
| A different call budget | `--speed` `0.25`, `0.5`, `2` or `4` |
| No revision | drop the `--prefetch` line and `cascade/rev-aware` |

The energy measurements came from the laptop's battery telemetry; that probe is not in this repository.

## Repository layout

```
llm/              scenarios, surrogate, PARITY scheduler, recorded model answers
alloc/            knapsack allocators (serial, threaded, CUDA, OpenACC), error and pop ledgers
sim/              Python crowd simulator, scenes, navigation
latent/           behaviour corpus, sentence embedding, autoencoder
order/            GPU work-ordering study
unity/            the Unity demo, and the checker for its C# port
bench/            experiments
figures/          plotting scripts
tests/            test suite
tools/            Unity sync and build, map data
paper/            earlier result tables and theory appendix
notebooks/        Colab GPU runs
docs/             images, proposal, Mysore Palace site data
```

## Citation

```bibtex
@inproceedings{parity2027,
  title     = {Energy-Frugal {LLM} Agent Crowds: Reusing Replies and Capping Per-Agent Drift},
  author    = {Pareek, Chhavi and Mehra, Hitarth and Patil, Chetan M and R, Hemavathy},
  booktitle = {2027 1st International Conference on Green Energy, Computing, and Communications (GreenTechCom)},
  year      = {2027},
  note      = {To appear}
}
```

<sub>Built at RV College of Engineering for Computer Graphics and Virtual Reality (CS373IA) and Parallel
Architecture and GPU Programming (CS372IA). Palace map data © OpenStreetMap contributors. The baseline is our own
implementation of the rules of MassLOD, the crowd system in Unreal Engine 5 by Epic Games.</sub>
