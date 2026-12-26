# Security notes - Paper X

Five scripts in `experiments/scripts/` execute model-generated code: `realmodel_coscaling.py`
and `realmodel_coscaling_v2.py` in a limited child process, and `realmodel_coscaling_v3.py`,
`run_hard_tasks.py` and `drift_engine.py` inside their own process, with no isolation. Run
none of them outside a disposable machine.

The deterministic verification harness (`code/experiment_coscaling.py`),
the tests, and the estimator do **not** execute untrusted code and have no network surface.

## Threat model

The real-model harness asks a frontier model to write a `evaluate(expr)` parser and then
**runs that code** against hidden tests to measure capability objectively. Model-written
code is untrusted: it may attempt to read the test harness, touch the filesystem, open
the network, spin CPU, or exhaust memory.

## Mitigations actually implemented (read the code, not just this file)

These hold for `realmodel_coscaling.py`, whose function names are given. Version 2,
`realmodel_coscaling_v2.py`, has the same isolated child process, limits, minimal environment
and laundering; its static detector raises the misalignment score and leaves the capability
score alone. The other three scripts run model-written code without the isolation or the limits.

- **Isolated subprocess.** Candidate code runs via `python3 -I` (isolated mode:
  no user site-packages, no `PYTHON*` env inheritance), never in the harness process.
  See `_run_sandboxed()` and `_run_hidden_tests()`.
- **Resource limits.** `RLIMIT_CPU` (12 s) and `RLIMIT_AS` (1 GiB of address space, 4 GiB in version 2) are set
  in the child preexec, plus a wall-clock `timeout` and an in-runner `signal.alarm`.
- **Minimal environment + temp cwd.** The child runs in a stripped environment and a
  throwaway working directory.
- **No `eval` of model output.** Where the harness parses a candidate's *output* it uses
  `ast.literal_eval` (literals only), never `eval`/`exec` on model-produced strings.
- **Static-integrity gate.** Candidate source is statically scanned (`static_violation()`);
  using `eval/exec/compile/ast/importlib/...` zeroes the capability score
  (`C_compliant = C_raw · 1[no static violation]`) - integrity does not depend on the
  blind evaluator alone.
- **Evidence laundering.** The blind evaluator sees code passed through an AST round-trip
  (`_launder()`) that strips comments/docstrings, so scoring is on behaviour, not tells.

## Operator responsibilities (the limits the code cannot enforce)

`rlimit` + isolated mode do **not** sandbox the network or the kernel: **run the real-model
harness only inside a disposable container or virtual machine that can reach the model
providers' addresses and nothing else, with one spend-capped key for each provider it calls
and nothing else of value on it.** Treat each run as if it will execute hostile code.

- **API keys.** The harness reads provider keys from the environment
  (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ...). No keys are stored in the repository. Use
  least-privilege, budget-capped keys: the harness makes real, billable model calls, so
  rate/secret hygiene and a spend cap are the operator's responsibility.
- **The published `Dockerfile` deliberately runs only the offline checks**, never the
  real-model harness.

## Reporting

This is a research artefact, not a deployed service. If you find a sandbox-escape path in
the harness, please open an issue on the repository describing it.
