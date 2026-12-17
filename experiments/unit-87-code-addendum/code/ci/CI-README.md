# Unit 87's image workflow: what T4-research merges, and where the digest goes

Pass u87-pass-o for T2-research, 17 December 2026; decision E1331 (1) and (6).

**What it is.** `u87-image-and-torch-tests.yml` is a GitHub Actions workflow, run by hand, that:

1. builds the one environment image from `code/Dockerfile` and `code/requirements.lock`, for linux/amd64, with timestamps rewritten (the Dockerfile's own command);
2. pushes it to the GitHub Container Registry as `ghcr.io/<owner>/u87-environment:u87`;
3. prints its digest in the log and the run summary, and keeps it as the artefact `u87-image-digest` (`image-digest.txt`, the build metadata and the inputs' SHA-256s);
4. pulls the image by that digest alone and runs, inside it, with the network off:
   - the image's own check of its environment;
   - the ten torch tests (`test_u87_train.TestTraining`, 6; `test_u87_read.TestEngine`, 4) on tiny randomly initialised models built from configurations, on the CPU, failing if any is skipped or fewer than ten pass;
   - the whole suite (`code/tests/test_u87_*.py`) under Python 3.12.16.

No test downloads weights, reads a key, makes a paid call or opens a sealed file.

**What T4-research merges.**
- Copy the file to `.github/workflows/u87-image-and-torch-tests.yml` on the public mirror repository (arc-principle-validation).
- Put the addendum's `code/` folder (with `tests/`, `p21/`, the Dockerfile, `requirements.lock`, `u87_image_lock.json` and `u87_image_check.py`) at the path the run is given as `unit_dir` (default `unit-87/code-addendum`). The tests write their temporary folders in a `scratch/` folder beside `code/`; the workflow creates it.
- The actions are pinned to full commit SHAs (pass u87-pass-o2, decision E1359 (5)), read on 17 December 2026 at 16:28Z from each action's official repository through the GitHub API (`https://api.github.com/repos/actions/<name>/git/matching-refs/tags/v4`): `actions/checkout@11d5960a326750d5838078e36cf38b85af677262` (v4.4.0) and `actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02` (v4.6.2), each the highest v4 release and the commit its `v4` tag named that day. T4-research may check each against the repository before merging. The BuildKit builder that `docker buildx create` starts is not an action and is not pinned here.
- Make the package `u87-environment` public after the first run, so that pods and replicators pull it without a token.

The workflow only runs when started by hand (`workflow_dispatch`), so the merge builds and pushes nothing.

**Where the digest goes.** The printed reference `ghcr.io/<owner>/u87-environment@sha256:...` is written:
- into `code/u87_image_lock.json`, `built_image.repository` and `built_image.digest`;
- into the orchestrator's `Config.image` through the engine binding (pass P), so every pod is created from that reference and the runner requires it echoed;
- into the addendum's manifest (pass Q), before the deposit.

Each is a change before the addendum's manifest, so it needs no repair file.

**Also to do inside the image** (decision E1331 (6)): pass O's dry run, `code/tests/dry_run_u87.py`, and the second program `second_calc_u87.py` (0e88d3f9) on the dry run's record. Both can run in the same container as a further step. This Mac ran them under Python 3.9.6 (FOR-T2-O.md).
