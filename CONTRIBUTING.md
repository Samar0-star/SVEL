# Contributing to SVEL

Thank you for helping strengthen **SVEL (Scientific Verification Engine Layer)**.

## Local Setup

```bash
git clone https://github.com/Samar0-star/SVEL.git
cd SVEL
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

All verification gates, empirical audits, and unit tests run locally with **zero API keys**.

## Verification Checklist Before Opening a PR

1. Run the Pytest suite:
   ```bash
   python3 -m pytest -v
   ```
2. Run the zero-token verification cage:
   ```bash
   python3 demo_verification_cage.py
   ```
3. Reproduce the local empirical audits:
   ```bash
   python3 benchmarks/run_verified_audits.py
   ```
4. Check CLI diagnostics:
   ```bash
   svel doctor
   ```
5. Never commit API keys, `.env` files, or unexecuted/erroring `.ipynb` notebooks.
6. Add Pytest unit tests under `tests/` for any new gate, kernel, validator, or CLI command.
