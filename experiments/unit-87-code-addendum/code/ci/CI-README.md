# Unit 87's image workflow: an optional second route to the run's environment

Written on 17 December 2026 (decision E1331 (1) and (6)); rewritten on 23 and 24 December 2026 (decision E1505).

**The run does not need it.** Every pod of the run is created from a published image, pinned by its digest in `code/u87_image_lock.json` (`environment_image`):

`docker.io/library/python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64`

The run's first pod installs `code/requirements.lock` (SHA-256 `a2be200589f1bb1c7a40074fb2dbc450d134af9543b18b56dd6517d1618f5d7d`) once, into a versioned folder on the network volume (`code/u87_env_install.py`), and every other pod checks that folder before its job starts. The code's own tests and the four pod-file faults run on the run's own pods, inside that environment, before any training job (`code/u87_stage_job.py tests`). No image built here leaves the workflow's own runner, and no digest of one goes into the lock, the run config or the addendum's manifest.

**What the workflow gives.** `u87-image-and-torch-tests.yml`, which stands in `.github/workflows/` of the public repository and here byte for byte:

1. builds one image from `code/Dockerfile`, which starts from the same published image and installs the same lock, for linux/amd64, with timestamps rewritten;
2. keeps it on the runner and pushes it nowhere: the image ends with the runner;
3. runs inside it, with the network off: the check of its environment (`code/u87_image_check.py`), the ten torch tests on tiny randomly initialised models on the CPU (failing if any is skipped), the whole suite through `code/u87_suite.py`, and the four pod-file faults through `code/u87_pod_faults.py`.

**It starts by hand alone, once the addendum is deposited.** Ten of the tests and faults F12 and F14 make tiny models with random weights, and nothing of this study trains or reads a model before the addendum and the lab folder stand (lines 39, 278 and 407). This code is public before its deposit, so no push and no pull request starts the workflow.

So anyone can check the same environment and the same code without a rented card. No test downloads weights, reads a key, makes a paid call or opens a sealed file.

**The two routes agree by test.** `code/tests/test_u87_env.py` holds the Dockerfile's base image to `environment_image`, its variables to the ones every job must hold (`u87_env_install.JOB_ENV`, but for the two that speak to NVIDIA's container runtime) and its pip options to the installer's; `code/tests/test_u87_pass_b.py` holds `requirements.lock` to `u87_image_lock.json`.

**The actions** are pinned to full commit SHAs (decision E1359 (5)), read on 17 December 2026 at 16:28Z from each action's official repository through the GitHub API: `actions/checkout@11d5960a326750d5838078e36cf38b85af677262` (v4.4.0) and `actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02` (v4.6.2). The BuildKit builder that `docker buildx create` starts is not an action and is not pinned.
