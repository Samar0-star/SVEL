# SVEL Master System Architecture

SVEL (**Scientific Verification Engine Layer**) comprises **285 Python files (107,361 lines)** in [`backend/`](../backend/) (including **201 core engine and module files / 83,085 lines** plus **84 domain skill scripts**), pairing campaign orchestration with deterministic physical reality gates, statistical permutation cages, and isolated subprocess execution.

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph S1["1. CAMPAIGN & DISCOVERY ORCHESTRATION"]
        A1["Scientific Objective"] --> A2["DeepResearchOrchestrator\n(deep_research_orchestrator.py)"]
        A2 --> B1["DiscoverySession & AssumptionGraph\n(discovery_orchestrator.py, assumption_graph.py)"]
        B1 --> B2["FailurePatternIndex\n(failure_patterns.py)"]
    end

    subgraph S2["2. CAUSAL WORLD MODEL & GNN ORACLE"]
        C1[("SQLite WAL WorldModel\n(world_model.py)")]
        C2["Causal BFS Interventions\n(causal_bfs.py)"]
        C3["GNN Intuition Oracle\n(gnn_oracle.py)"]
        C1 <--> C2
        C1 --> C3
    end

    subgraph S3["3. DETERMINISTIC REALITY & PHYSICS CAGE"]
        E1["RealityConstraints & DerivationGate\n(reality_constraints.py)"]
        E2["Thermodynamic & QR-Benettin Kernels\n(physics_kernels.py)"]
        E3["StatisticalGroundingValidator\n(statistical_grounding.py)"]
    end

    subgraph S4["4. ADVERSARIAL FALSIFICATION & THE MORGUE"]
        F1["FalsificationEngine\n(falsification_engine.py)"]
        F2[("The Morgue JSONL Graveyard\n(the_morgue.py)")]
        F1 -- "FALSIFIED / FRAGILE" --> F2
    end

    subgraph S5["5. AST INSPECTION & HERMETIC EXECUTION"]
        G1["ASTSecurityInspector\n(ast_inspector.py)"]
        G2["HermeticSandbox\n(execution_cage.py)"]
        G1 --> G2
    end

    subgraph S6["6. EPISTEMIC GOVERNANCE & DOSSIER EXPORT"]
        H1["EpistemicRegulator\n(epistemic_regulator.py)"]
        H2["DiscoveryScorer & PowerAnalyzer\n(core/validation/)"]
        H3["EpistemicDossierComposer\n(dossier_composer.py)"]
        H1 --> H2 --> H3
    end

    B1 --> C3
    C3 --> E1
    E1 -- "PASS" --> E2 --> E3 --> F1
    E1 -- "FAIL" --> F2
    F1 -- "SURVIVES" --> G1 --> H1
```

---

## 2. Core Modules

### 1. Campaign & Discovery Orchestration
* **Modules**: [`backend/orchestration/deep_research_orchestrator.py`](../backend/orchestration/deep_research_orchestrator.py), [`backend/discovery/discovery_orchestrator.py`](../backend/discovery/discovery_orchestrator.py), [`backend/discovery/assumption_graph.py`](../backend/discovery/assumption_graph.py), [`backend/discovery/failure_patterns.py`](../backend/discovery/failure_patterns.py), [`backend/discovery/adversarial_executor.py`](../backend/discovery/adversarial_executor.py)
* Manages multi-cycle discovery loops, load-bearing assumption graphs (automatically pruning descendant claims when an upstream assumption is refuted), and recurring failure pattern indexing.

### 2. Causal World Model & GNN Oracle
* **Modules**: [`backend/core/world_model.py`](../backend/core/world_model.py), [`backend/graphs/gnn_oracle.py`](../backend/graphs/gnn_oracle.py), [`backend/graphs/causal_bfs.py`](../backend/graphs/causal_bfs.py), [`backend/memory/provenance_db.py`](../backend/memory/provenance_db.py), [`backend/memory/vectorstore.py`](../backend/memory/vectorstore.py)
* Stores verified domain facts in an ACID SQLite WAL store with causal path traversal and optional graph neural link prediction + deterministic hash-embedding fallback.

### 3. Deterministic Reality & Physics Kernels
* **Modules**: [`backend/discovery/reality_constraints.py`](../backend/discovery/reality_constraints.py), [`backend/experiments/kernels/physics_kernels.py`](../backend/experiments/kernels/physics_kernels.py)
* Pure-Python verification enforcing:
  * Conservation of energy, Carnot bounds (`ThermodynamicKernel`), Stefan-Boltzmann radiation limits, and consistent superconducting regime checks.
  * Fail-closed quantitative derivation checks (`DerivationGate`) and necessity checks (`validate_necessity`).
  * Full Lyapunov spectrum integration (`BenettinKernel`), symplectic Størmer-Verlet / Yoshida integrators, Poincaré sections, and recurrence quantification analysis (RQA).

### 4. Statistical Grounding & Popperian Falsification
* **Modules**: [`backend/core/validation/statistical_grounding.py`](../backend/core/validation/statistical_grounding.py), [`backend/experiments/kernels/falsification_engine.py`](../backend/experiments/kernels/falsification_engine.py), [`backend/epistemic/the_morgue.py`](../backend/epistemic/the_morgue.py)
* Runs Monte Carlo permutation testing, perturbation attacks (outliers, noise, label swaps, dropout, distribution shifts), confounder injection, specification-curve checks, and persistent JSONL tombstone storage (`TheMorgue`).
* Rejects unscaled dimensional quantities (`delta_g`, `rmsd`, `kd`, unstandardized `beta`) fail-closed when evaluated against an $\mathcal{N}(0,1)$ parametric null without a standard error, `p_value`, or resampling function.

### 5. AST Safety Cage & Hermetic Subprocess Sandbox
* **Modules**: [`backend/sandbox/ast_inspector.py`](../backend/sandbox/ast_inspector.py), [`backend/sandbox/execution_cage.py`](../backend/sandbox/execution_cage.py), [`backend/execution/sandbox.py`](../backend/execution/sandbox.py)
* Static AST security visitor blocks forbidden network/process/filesystem modules, aliased symbol imports (e.g. `from os import unlink as u`), destructive OS/Path calls, forbidden builtins (`eval`, `exec`, `compile`, `__import__`, `getattr`, `open`), and dunder reflection escapes (`__subclasses__`, `__globals__`).
* `HermeticSandbox` executes validated scripts in an isolated temporary directory with parent environment secrets stripped.

### 6. Epistemic Governance & Dossier Export
* **Modules**: [`backend/epistemic/epistemic_regulator.py`](../backend/epistemic/epistemic_regulator.py), [`backend/epistemic/dossier_composer.py`](../backend/epistemic/dossier_composer.py), [`backend/core/validation/discovery_scorer.py`](../backend/core/validation/discovery_scorer.py), [`backend/core/validation/power_analyzer.py`](../backend/core/validation/power_analyzer.py)
* Tracks belief updates in log-odds, runs power analysis and multi-dimensional rigor scoring, and emits SHA-256 checksummed Markdown + JSON audit dossiers directly from verified empirical findings.
