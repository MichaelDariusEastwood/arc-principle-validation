# Reproducibility - Paper X

Everything in this paper except the live-model experiment is deterministic and reproducible
offline in under a minute. This file says exactly which command reproduces which claim, and
- as honestly - which claim **cannot** yet be reproduced because the experiment has not been run.

## Environment

- Python 3.11 (tested 3.11.15). Dependencies and tested versions: `requirements.txt`.
- `pip install -r requirements.txt`  (numpy, scipy, matplotlib; pytest for tests).
- Or use the container: `docker build -t paperx . && docker run --rm paperx`.

## One command

```bash
make all        # install + verify (harness) + test-all (four test files)
```

## What reproduces what

| Claim in the paper | Command | Artefact produced | What it establishes |
|---|---|---|---|
| Theorems 1-6 numerically consistent with their closed forms (E1-E9) | `make verify` (`code/experiment_coscaling.py`) | `code/results/verdicts.json`, `code/results/report.txt`, `code/figures/*.png` (compare them with the committed copies in `results/` and `figures/`) | code matches the maths (10/10 internal-consistency + integrator checks) |
| Regression: harness output is stable | `make test` (`code/test_coscaling.py`) | - | 12 assertions on the harness |
| **Separately written** regression checks of the corrected theorems | `make test-independent` (`code/test_theorems_independent.py` and `code/test_theorems_independent_v1_19.py`) | - | 187 parametrised cases in 50 test functions, in two files (no harness import): 104 for the corrected Theorems 1 to 7 (19 October 2026; `verification/2026-10-19.md`) and 83 for the statements version 1.19 adds; all 187 passed in a run of 5 December 2026, and ten faults planted in the second file were each caught |
| β/k estimator recovers known exponents | `make estimator` | stdout | synthetic identifiability only |
| Real-model harness plumbing | `make selftest` | `results/realmodel/*_selftest.json` | deterministic stub, **not data** |

The regression suite and the theorem suite are written separately: `test_coscaling.py` shares
the harness integrator, while the theorem suite, in two files, re-implements the dynamics
with `scipy.solve_ivp` and matrix exponentials, so a coding error in the harness cannot make
the two agree. `make test-all` runs both suites and a short file of edge cases. None of them is
a proof, and none tests the model against a real system.

## Determinism

Random seed is fixed (`7`) in the harness; figures and verdicts are byte-reproducible on a
fixed library stack. `code/experiment_coscaling.py` writes to the current directory by
default (`COSCALING_OUTDIR=.`). `make verify` runs it inside `code/`, so its output lands
there; `python3 code/experiment_coscaling.py`, run from the paper root, rewrites the committed
`results/` and `figures/`.

## What is NOT reproducible here (stated plainly)

- The **`β > k` threshold on a real system.** Not run. The intended test is set out in the
  paper (Sections 7 and 9.2) and is not yet registered on OSF; `experiments/PROTOCOL.md` is
  the draft plan of June 2026, kept as a record.
- The **first Claude run** is a pilot: `n = 1`, one task, same-family scorer,
  IV.d non-compliant, H1/H2 false. It corroborates the corrector *mechanism* only and is
  **not** evidence for the threshold (see `NEGATIVE_RESULTS.md`).
- The **three model runs of 2 July 2026** need live models too. None measures the criterion,
  and the paper withdraws one of them as evidence (`NEGATIVE_RESULTS.md`, section 8).

## Continuous integration

A GitHub Actions workflow, `.github/workflows/five-minute-checks.yml`, runs the first theorem
suite on Python 3.11 and 3.13 on every push. GitHub's hosted runs have not started since
10 October 2026, so a failed mark on a later commit is a job that did not start. To run the same suite
yourself, from this folder:

```bash
python3 -m pytest -q code/test_theorems_independent.py
```

## Honesty ladder

The status of every load-bearing claim - proved-in-model / internally-verified /
synthetically-validated / real-model-pilot / open - is in `CLAIMS.md`. Nothing in this
repository should be read one rung higher than it is placed there.
