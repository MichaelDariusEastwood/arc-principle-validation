# The scripts in this folder

These are the runners and tools of June and July 2026, kept as records. None of them is a test of the paper's criterion. The paper (version 1.19, Section 9.1) says what each recorded run supports:

- `realmodel_coscaling_v3.py`, the merged harness: 18 trajectories on 2 July 2026. All 216 of its stored panel-score arrays are empty, and its settings do not show that an evaluator ever returned a usable score.
- `run_hard_tasks.py`, with the tasks in `hard_tasks_v3.py`: 45 trajectories on 2 July 2026, and both headline contrasts false.
- `drift_engine.py`, written to produce reward hacking: 45 trajectories on 2 July 2026. Its arms were given different instructions and temperatures, its scorer and its engine came from the same provider, and a failed score could be recorded as zero. The paper withdraws the run as evidence of the mechanism.

Each of the three runs model-written code inside its own process, with no isolation: read [`SECURITY.md`](../../SECURITY.md) first. [`README_V2_UPGRADE.md`](../README_V2_UPGRADE.md) lists the other scripts here.
