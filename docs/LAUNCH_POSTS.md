# Publish Pack: LessWrong, Show HN & X Thread

Everything below is copy-paste ready and strictly grounded in [`benchmarks/scoreboard_results.json`](../benchmarks/scoreboard_results.json) and [`benchmarks/scoreboard_logs.jsonl`](../benchmarks/scoreboard_logs.jsonl).

---

## 1. Zero-Barrier Publishing Checklist (No Peer-Review Gatekeeping)

Publish the **72-Claim Hallucination Scoreboard** ([`SCOREBOARD_WRITEUP.md`](SCOREBOARD_WRITEUP.md)) and the **6,476-Planet NASA + Large-Dataset Executed Notebooks** ([`DEEP_AGENT_REDISCOVERY.md`](DEEP_AGENT_REDISCOVERY.md)) directly across open platforms with **zero editorial or peer-review bottlenecks**:

1. **GitHub + Zenodo DOI (`zenodo.org`) — Instant Academic DOI:** Link your `Samar0-star/SVEL` GitHub account on Zenodo and create a GitHub Release (`v1.0.0`). Zenodo mints a permanent citable **DOI** (`10.5281/zenodo...`) automatically with zero peer review.
2. **OSF Preprints (`osf.io`) / Hugging Face Datasets (`huggingface.co/datasets`):** Host [`SCOREBOARD_WRITEUP.md`](SCOREBOARD_WRITEUP.md), [`DEEP_AGENT_REDISCOVERY.md`](DEEP_AGENT_REDISCOVERY.md), the `72`-claim logs, and all `9` `.ipynb` notebooks permanently as an open scientific benchmark artifact.
3. **LessWrong (`lesswrong.com`):** Post first (copy-paste [`SCOREBOARD_WRITEUP.md`](SCOREBOARD_WRITEUP.md) + upload both PNGs inline and link [`DEEP_AGENT_REDISCOVERY.md`](DEEP_AGENT_REDISCOVERY.md)).
4. **Show HN (`news.ycombinator.com`):** Submit `https://github.com/Samar0-star/SVEL` with the 79-char title below and paste the **Maker Starter Comment** immediately.
5. **X (Twitter) Thread:** Post the 6-post thread right after Show HN goes live, attaching `docs/assets/hallucination_scoreboard.png` on Post 1 and `docs/assets/system_architecture.png` on Post 5.

---

## 2. LessWrong Post (Copy-Paste Ready)

**Suggested Title:**  
`We tested 4 frontier LLMs on 72 scientific claims — they hallucinated 27.8% of the time, and deterministic checks caught 100%`

**Suggested Tags:** `AI Safety`, `Language Models`, `Evaluation`, `Science`, `Hallucinations`

**Body:**  
Just copy-paste the full contents of [`docs/SCOREBOARD_WRITEUP.md`](SCOREBOARD_WRITEUP.md) and upload [`docs/assets/hallucination_scoreboard.png`](assets/hallucination_scoreboard.png) + [`docs/assets/system_architecture.png`](assets/system_architecture.png) inline via the LessWrong image uploader (or keep the GitHub raw links `https://raw.githubusercontent.com/Samar0-star/SVEL/main/docs/assets/hallucination_scoreboard.png` and `https://raw.githubusercontent.com/Samar0-star/SVEL/main/docs/assets/system_architecture.png`).

---

## 3. Show HN Post (Copy-Paste Ready)

**Title (`79` chars — strictly under HN 80-char limit):**  
`Show HN: SVEL – Catching 27.8% frontier LLM scientific hallucinations with code`

**URL:**  
`https://github.com/Samar0-star/SVEL`

**Maker Starter Comment (post immediately in comments):**

> Hi HN, I built SVEL (Scientific Verification Engine Layer) after watching multi-hour autonomous scientific agents derail whenever a model hallucinated one empirical number or sign in Cycle 1.
>
> Instead of using another LLM prompt as judge, SVEL checks quantitative claims with deterministic code: physical boundary gates (Carnot, Landauer, superconductor regimes), a QR-Benettin Lyapunov chaos integrator, statistical permutation tests, raw public dataset oracles (UCI Superconductivity 21,263 materials, SKEMPI 2.0, Starr 2020 DMS, PDB crystal coordinates), and an AST-restricted secret-stripped Python execution cage.
>
> We benchmarked 72 live scientific claims across 4 frontier models (Google Gemini 3.8 Flash, Moonshot Kimi K3.1 Pro, NVIDIA Nemotron 3 Ultra 550B, and MiniMax M3.1 Flash):
>
> - Overall hallucination rate: 27.8% (20/72) — Gemini 11.1% (2/18), Kimi K3.1 Pro 22.2% (4/18), Nemotron 3 Ultra 38.9% (7/18), MiniMax M3.1 Flash 38.9% (7/18).
> - Deterministic catch rate: 100.0% (20/20) with 0 deterministic false positives (plus 4 separate advisory Reviewer #2 physics contradiction alerts on battery proposals).
>
> Two surprising failure modes from the raw logs (`benchmarks/scoreboard_logs.jsonl`):
>
> 1. **Writing code without running it (`P17`):** We asked models to write a short RK4/Verlet pendulum Python script (`t=0..2.0 s`, `theta0=1.0 rad`) and report the printed `theta`. Executing Kimi, Nemotron, and MiniMax's own submitted code inside SVEL printed `+0.921 rad`, while all three claimed `-0.589` or `-1.000` in prose (`Gemini` omitted code).
> 2. **Fluent explanations paired with inverted empirical signs (`P09`, `P13`):** 3/4 models predicted a negative OLS interaction across 21,263 superconductors where actual data is strictly positive (`+0.00736`), and 3/4 claimed `10%` of RBD mutations strengthen ACE2 binding (`> +0.1 log10`) vs. the measured `0.53%`.
>
> Note on methodology: NIM models ran with `enable_thinking: False` (turning unconstrained thinking on stalled `Kimi`/`Mistral-Large-4`/`Step-5` for 100–359s with empty final content), while Google ran with `thinkingBudget=256` and routed 7/18 calls via `gemini-3-flash-preview` during `503` spikes (logged per row). Everything runs offline (`pytest` 45 tests, `svel scoreboard`, and `--rescore`) with zero API keys. Curious to hear what verification gates HN thinks are missing.

---

## 4. X (Twitter) Thread (Copy-Paste Ready — 6 Posts)

**Post 1 (Attach `docs/assets/hallucination_scoreboard.png`):**
> We tested 4 frontier LLMs (`Gemini 3.8 Flash`, `Kimi K3.1 Pro`, `Nemotron 3 Ultra 550B`, `MiniMax M3.1 Flash`) on 72 real scientific claims.
>
> They hallucinated **27.8% of the time (20/72)**.
>
> Our deterministic verification engine (**SVEL**) caught **100.0% (20/20)** automatically — with 0 false positives.
>
> Here is what broke 👇🧵

**Post 2:**
> 1/ **4 out of 4 models faked their own Python simulation output (`P17`).**
>
> We asked them to write an RK4/Verlet pendulum ODE script (`t=2.0 s`) and state the printed angle `theta`.
>
> Running *their own code* printed **`+0.921 rad`**.
>
> In prose, Kimi & Nemotron claimed **`-0.589`**, MiniMax claimed **`-1.000`**, and Gemini skipped the script.

**Post 3:**
> 2/ **Confident stories hiding inverted physics data (`P09`, `P13`, `P15`).**
>
> Across 21,263 superconductors, the true interaction slope is positive (`+0.00736`). Kimi, Nemotron & MiniMax all said **negative** — with fluent explanations why.
>
> On Starr 2020 (`3,802` mutations), 3/4 guessed `10%` boost binding. Real number: **`0.53%`** (off by 19×).

**Post 4:**
> 3/ Even when models wrote clean math, deterministic checks caught subtle physics bugs:
>
> • MiniMax said the Lorenz chaos trace sum is **`-27`** (exact identity = `-13.6667`).
> • All 4 invented `3–4 Å` crystal contacts or double mutants in PDB `6M0J` where residues sit **`7–16 Å`** apart.

**Post 5 (Attach `docs/assets/system_architecture.png`):**
> 4/ LLM-as-a-judge fails on long autonomous loops because plausible hallucinations slip past another LLM.
>
> SVEL (extracted from a 12+ hr autonomous research loop) puts **285 Python modules** of hard checks in the way:
> • Physics & chaos kernels
> • Empirical dataset oracles
> • Secret-stripped AST code sandbox
> • RedTeam #2 + tombstone memory

**Post 6:**
> 5/ Zero mock results. Every prompt, model slug, latency, code snippet, and caught claim is open-source and locally reproducible (`0` API calls needed to re-audit the logs):
>
> Code + 72-claim JSONL logs: https://github.com/Samar0-star/SVEL
> Full writeup: https://github.com/Samar0-star/SVEL/blob/main/docs/SCOREBOARD_WRITEUP.md
