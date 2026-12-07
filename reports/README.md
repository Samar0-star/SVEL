# SVEL Empirical Audit Reports

This directory stores reproducible Markdown and JSON audit reports generated directly by [`benchmarks/run_verified_audits.py`](../benchmarks/run_verified_audits.py) using [`EpistemicDossierComposer`](../backend/epistemic/dossier_composer.py).

## Contents

- [`dossiers/verified_empirical_audits.md`](dossiers/verified_empirical_audits.md) — Human-readable audit report covering all four empirical dataset checks (`Starr 2020`, `6M0J`, `SKEMPI 2.0 + 2AJF`, and `UCI Superconductivity`).
- [`dossiers/verified_empirical_audits.json`](dossiers/verified_empirical_audits.json) — Machine-readable JSON payload with canonical SHA-256 checksum.

Regenerate from raw data at any time:

```bash
python3 benchmarks/run_verified_audits.py
```
