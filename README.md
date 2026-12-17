# PARITY

**Crowds of thousands on a fixed compute budget, with a cap on how far any one agent may drift.**

A simulated crowd cannot give every person full behaviour, navigation, animation and geometry on every
frame, or a language-model call for every decision. Something has to be approximated. Most systems choose
by distance from the camera and never check what that did to the people nobody was watching.

PARITY keeps a running error account for every agent. It spends the budget where it matters most, and
steps in to repair an agent whose error is about to pass a set cap, whether or not anyone is looking.

The repository applies this idea to two problems:

| | What is rationed | What is bounded | Where |
|---|---|---|---|
| **LLM-driven crowds** (the paper) | calls to a local 7–9B model | each agent's drift from the model's own choices | [`llm/`](llm), [`bench/llm_agents.py`](bench/llm_agents.py) |
| **Real-time rendered crowds** (the demo) | milliseconds per frame | each agent's drift from full simulation | [`alloc/`](alloc), [`unity/`](unity) |

**Contents:** [Demo](#demo) · [Paper](#paper) · [How it works](#how-it-works) · [Results](#results) ·
[Getting started](#getting-started) · [Repository layout](#repository-layout)

## Demo

[![Watch the PARITY demo on YouTube](docs/img/demo.jpg)](https://youtu.be/ryO4jXtrnhI)

**[▶ Watch the demo on YouTube](https://youtu.be/ryO4jXtrnhI)** (1 min 26 s)

Two copies of one 6,000-person crowd, with the same start and the same camera. **Left:** a baseline that
follows the rules of MassLOD, Unreal Engine 5's crowd system. **Right:** PARITY, given the same compute
budget unless the tour changes it on purpose. In the drift view, red means past the cap and a green flash
means PARITY has just repaired that person.

The video follows the demo's guided tour: flying through the crowd, inspecting one person in both copies,
looking away and coming back, switching the error ledger off and on, and changing the budget live. It ends
with two players sharing one PARITY crowd.

<details>
<summary><b>More scenes</b> (baseline left, PARITY right; orange rings mark drifted agents)</summary>

| Open plaza | Transit hub with a ticket queue | Corridor with a bottleneck |
|---|---|---|
| ![Plaza](docs/img/plaza.jpg) | ![Transit hub](docs/img/hub.jpg) | ![Corridor](docs/img/corridor.jpg) |

</details>

## Paper

> **Energy-Frugal LLM Agent Crowds: Reusing Replies and Capping Per-Agent Drift**<br>
> Chhavi Pareek, Hitarth Mehra, Chetan M Patil, Hemavathy R<br>
> *GreenTechCom 2027 (IEEE), Bhubaneswar, India, February 2027. Accepted, to appear.*

On our laptop, a crowd of 2,000 LLM-driven agents would need 7 to 15 seconds of model time per simulated
second, so a small surrogate model has to make most of the decisions. The paper gets more out of each call
in two ways:

- **Speculative revision.** The surrogate's choice takes effect at once. If the model later answers the
  same situation, the choice is kept or resampled so that it follows the model's distribution exactly.
  One reply can correct many agents.
- **The PARITY ledger.** Each agent is charged for its estimated drift. A choice that would push the
  charge past the cap waits for the model instead. Because drift has to be predicted here, the cap can
  occasionally be passed; the results below say how often.

```bibtex
@inproceedings{pareek2027energyfrugal,
  title     = {Energy-Frugal {LLM} Agent Crowds: Reusing Replies and Capping Per-Agent Drift},
  author    = {Pareek, Chhavi and Mehra, Hitarth and Patil, Chetan M and R, Hemavathy},
  booktitle = {2027 1st International Conference on Green Energy, Computing, and Communications (GreenTechCom)},
  year      = {2027},
  note      = {Accepted, to appear}
}
```

## How it works

### LLM-driven crowds

```mermaid
flowchart LR
  A["Agent must decide"] --> C{"Model's answer<br/>already cached?"}
  C -- yes --> ACT["Act"]
  C -- no --> L{"Surrogate's choice<br/>fits under the cap?"}
  L -- yes --> S["Act now,<br/>open to revision"]
  L -- no --> W["Wait for the model<br/>(30 s at most)"]
  W --> Q["Scheduler<br/>fixed call budget"]
  S -.-> Q
  Q --> M["Local LLM"]
  M -- "each reply: cached, revises open choices,<br/>retrains surrogate, recalibrates charges" --> C
```

### Real-time rendered crowds

Every frame, PARITY picks one tier per axis for each agent. This is a multiple-choice knapsack under two
budgets: the frame time for the whole crowd, and the drift cap for each agent.

| Axis | Tier 0 | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|---|
| Behaviour | latent, 16 dims | latent, 8 dims | latent, 4 dims | surrogate |
| Navigation | ORCA, 10 neighbours | ORCA, 4 neighbours | separation | none |
| Animation | 12-joint gait | 8 joints | 3 joints | frozen pose |
| Geometry | full mesh | reduced mesh | minimal mesh | impostor |

```mermaid
flowchart LR
  CORE["View-invariant core<br/>goal, route, exit, queue"] --> SAL["Salience<br/>size on screen, occlusion"]
  SAL --> ALLOC["Knapsack allocator<br/>Lagrangian bisection"]
  CTRL["Frame-time controller"] --> ALLOC
  LED["Error ledger<br/>drift cap per agent"] --> ALLOC
  POP["Pop ledger<br/>limits visible switching"] --> ALLOC
  ALLOC --> FINE["Simulate each agent<br/>at its tier"]
  ALLOC --> REND["Instanced renderer"]
  FINE -- "drift" --> LED
  REND -- "measured time" --> CTRL
```

Five rules hold throughout:

1. Costs are measured on the running machine, never written in by hand.
2. Behaviour and animation decode from one learned latent, so their errors share a unit.
3. No configuration may take an agent past its drift cap.
4. Goals, routes, exits and queue places are always simulated and never traded away.
5. Each frame's tiers order the next frame's work.

## Results

### LLM-driven crowds (the paper)

Four open 7–9B models, three scenarios and two crowd sizes make 24 settings, each run on 30 paired seeds.

| Question | Result |
|---|---|
| Does revision help? | Mean drift fell for all five schedulers in all 24 settings. The same mean drift took about 30% fewer calls. |
| Does PARITY save calls? | In the museum evacuation, PARITY with revision matched the best standard scheduler using 46–47% of its calls. In the airport it needed 7% more. |
| Does the ledger protect individuals? | In the Gemma museum, with revision on for everyone, agents spent 0.11–0.16% of their time over the cap under PARITY, 2.2–2.5 times less than under the best baseline. |
| What does that cost? | Agents waited 16–19 s per agent-hour. A revision-aware cascade had lower mean drift in 20 of 24 settings, so it is the better choice if only the average matters. |
| How much energy? | 15–20 J per model call and 0.53 mJ per scheduler decision, from one laptop's own battery telemetry. |

### Real-time rendered crowds

Measured on an Apple M4 laptop with 8,000 agents unless stated.

| Question | Result |
|---|---|
| Is drift bounded? | PARITY's worst agent stayed at or below 0.99 of the cap in every run (plaza and palace, three seeds). The MassLOD baseline's reached 4.2–6.1 times the cap. |
| Is the picture better? | Not at the baseline's own frame time of about 7 ms. With 10–20 ms, PARITY reaches image quality that no baseline setting we tried does. |
| Does the crowd behave like the full simulation? | Ten minutes into the palace evacuation, PARITY had 4–5% more people out than the full simulation; the baseline had 66–71% more. In a 260-agent corridor, PARITY's door flow was 8–19% low and the baseline's 42–59% high. PARITY's walking and gate rates are calibrated on one full-simulation run. |
| Does the allocator scale? | On a Tesla T4, the CUDA version makes the same choices as the serial reference, 23 times faster at 10,000 agents and 106 times faster at 100,000. |
| Is the engine port correct? | The C# allocator agreed with the Python reference on all 158,560 agent decisions checked. |

[STATE.md](STATE.md) is the full research log. It includes the predictions recorded before each run, the
ones that failed, and the known limits.

## Getting started

### Python

The simulator, allocators and LLM experiments were run on Python 3.14.

```bash
git clone https://github.com/chhavi-pareek/cgvr && cd cgvr
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy numba matplotlib pytest     # latent/ also needs: torch sentence-transformers
pytest -q tests/                                    # about 5 minutes
```

### Try the paper's method (about 10 seconds, no LLM needed)

The models' recorded answers are in `llm/tables/`, so the schedulers can be compared without running a
model. This is the Gemma museum with 1,000 agents and two of the paper's thirty seeds:

```bash
python -m bench.llm_agents --scenario museum_mem --model gemma2:9b --agents 1000 --seconds 900 --seeds 30 31 \
  --cache --fill --fixed-share --risk 0.2 0.5 --rehearse 0.2 --max-wait 30 --strict --kernel factored \
  --prefetch 30 60 120 --revise 60 --rev-aware charge \
  --policies "parity/risk strict reh wait 30" round_robin cascade/rev-aware
```

For the paper's other settings, change `--scenario` (`station_mem`, `museum_mem`, `airport_mem`), `--model`
(`qwen2.5:7b`, `gemma2:9b`, `mistral:7b`, `llama3.1:8b`), `--agents` and `--seeds` (30–59). Station runs use
`--seconds 1800`.

### Unity demo

The repository holds the project's `Assets/` only. Create an empty Unity 6 project (built-in render
pipeline), then:

```bash
export PARITY_UNITY_PROJECT=/path/to/project
export PARITY_UNITY_BIN=/path/to/Unity              # the editor binary
bash tools/sync_unity.sh --smoke                    # copy the assets, compile, run the smoke test
```

Open the project and press Play. The demo starts by itself in any scene; press `N` to begin the guided tour.

| Key | Action | Key | Action |
|---|---|---|---|
| `N` / `B` | next / previous tour chapter | `F` | fly (`WASD`, `Q`/`E`, right-drag) or return to orbit |
| click, `1`, `2` | inspect a person, go to them, look away | `L` | error ledger on / off |
| `C` | colour by clothing, drift or tier | `Esc` | leave the tour and show every panel |

### Other entry points

```bash
python -m tools.gen_oracle_cases                    # check the C# allocator against Python (needs dotnet)
python -m bench.gpu_share --live                    # a live LLM and the renderer on one GPU (needs Ollama)
bash tools/build_bench.sh win64                     # standalone benchmark, runs without Unity
```

## Repository layout

| Path | Contents |
|---|---|
| [`llm/`](llm) | scenarios, surrogate, PARITY scheduler, live model server, recorded model answers |
| [`alloc/`](alloc) | knapsack allocators (serial, threaded, CUDA, OpenACC) and the error and pop ledgers |
| [`sim/`](sim) | Python crowd simulator, scenes, navigation, surrogate behaviour |
| [`latent/`](latent) | behaviour corpus, sentence embedding, autoencoder |
| [`order/`](order) | study of work ordering on the GPU |
| [`unity/`](unity) | Unity demo and engine port, and the C#-against-Python checker |
| [`bench/`](bench), [`figures/`](figures) | experiments and plotting scripts |
| [`tests/`](tests), [`tools/`](tools) | test suite; Unity sync, build and data tools |
| [`paper/`](paper), [`notebooks/`](notebooks) | earlier result tables and theory appendix; Colab GPU runs |
| [`docs/`](docs) | images, original proposal, Mysore Palace site data |

## Acknowledgements

Developed at RV College of Engineering, Bengaluru, for Computer Graphics and Virtual Reality (CS373IA) and
Parallel Architecture and GPU Programming (CS372IA). The palace scene uses map data © OpenStreetMap
contributors. MassLOD and Unreal Engine belong to Epic Games; the baseline here is our own
reimplementation of MassLOD's rules.
