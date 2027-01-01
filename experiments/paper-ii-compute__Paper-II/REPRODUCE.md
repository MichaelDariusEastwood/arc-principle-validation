# Reproduce: the sequential and parallel accuracy runners (Paper II)

The runners pose problems to language models at increasing reasoning depth (the sequential condition) and as a majority vote over several samples (the parallel condition), and fit a scaling exponent to each condition. The result and its status are stated in the paper's folder, `papers/Paper-II-Experimental-Validation/`.

## What is here

- `scripts/arc_paper_ii_validation_v2.py`: the multi-model runner. It wrote `results/arc_paper_ii_<model>.json` (five files) and `results/arc_paper_ii_combined.json`: it writes those names, and its `VERSION`, `2.1`, is the `version` the files record.
- `scripts/arc_paper_ii_validation_v1_deepseek.py`: a single-model runner with fixed token budgets and sample counts.
- `scripts/arc_validation_deepseek.py`: the same budgets and counts, with a gateway option. It imports its gateway helper from `archive.validation.eden_gateway`, a path that is not in this repository, and stops if that import fails; `experiments/shared/eden_gateway.py` defines the names it imports.
- `results/arc_deepseek_results_20260121_175028.json` has the file name that both single-model runners write; the recorded files do not say which of the two wrote it.
- `scripts/regenerate_figure_15.py`: redraws `figures/figure_15_complete_summary.png` from values written into the script. `figures/` holds the figures of earlier versions of Paper II, kept as dated history, and figure 15 is one the paper has retired: they show the early single-model estimate, retracted on 17 March 2026, as a result. [`figures/README.md`](figures/README.md) gives their status, and the paper's current PDF carries its present figures.
- `analysis/arc_paper_ii_shared_setting_check.py`: reads the stored counts and calls no model. It gives the exchanged, pooled and binomial estimates of Section 5.5.3 of the paper (version 2.26, 31 December 2026).

## To check the published figures

`python3 analysis/arc_paper_ii_shared_setting_check.py results` (needs `numpy` and `scipy`).

Expected for Gemini 3 Flash, sequential then parallel: 0.59 and 0.31 as run; -0.47 and 0.73 with the two runs of the shared setting exchanged; 0.18 and 0.57 with them pooled; and 1.45, with a 95 per cent interval of about 0.5 to 2.9, for the binomial fit to all five sequential levels. For DeepSeek's reasoning model: 3.05 and 0.00 as run; 0.00 and 0.95 exchanged; 1.56 and 0.65 pooled.

## What a run needs

- Python 3 with `numpy` and `scipy`; for the providers a run uses, `openai`, `anthropic` and `google.genai` (the v2 runner's import lines). The single-model runners import `openai`; the figure script imports `matplotlib` and `numpy`.
- Environment variables, by name: `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY` and `XAI_API_KEY` (v2 runner); `DEEPSEEK_API_KEY` (both single-model runners; the gateway runner's messages also name `EDEN_GATEWAY_URL` and `EDEN_GATEWAY_API_KEY`).
- A run makes paid calls to model providers.

## How to run it

`python3 scripts/arc_paper_ii_validation_v2.py`, with these options:

- `--model`: choices `deepseek`, `openai`, `anthropic`, `gemini`, `groq-qwen3`, `grok-4-fast`, `all`; help `Model to test (default: all)`
- `--mode`: choices `sequential`, `parallel`, `both`; help `Test condition (default: both)`
- `--problems`: choices `all`, `tier1`, `tier2`, `tier3`; help `Problem set (default: all)`
- `--repeats`: help `Repeats per problem per depth (default: 3)`
- `--parallel-counts`: help `Comma-separated parallel sample counts (default: 1,3,5,9)`
- `--output-dir`: help `Output directory (default: ./arc_paper_ii_results)`
- `--verify`: help `Cross-verify answers with a different model (4-layer blinding)`
- `--resume`: help `Resume from checkpoint if available`

`scripts/arc_paper_ii_validation_v1_deepseek.py`, `scripts/arc_validation_deepseek.py` and `scripts/regenerate_figure_15.py` take no arguments.

## What it writes

- v2 runner: `arc_paper_ii_<model>.json` for each model and `arc_paper_ii_combined.json`, in `--output-dir`.
- Single-model runners: `arc_deepseek_results_<timestamp>.json`, in the directory they are run from.
- Figure script: run it from `scripts/`. It overwrites the recorded `../figures/figure_15_complete_summary.png` and then stops with a SameFileError, because its last step copies the file onto itself.

## What the recorded files hold

- `results/arc_paper_ii_<model>.json`: `model` `deepseek`, `gemini`, `grok-4-fast`, `groq-qwen3` or `openai`; `n_problems` `18` (`deepseek`, `gemini`, `grok-4-fast`) or `30` (`groq-qwen3`, `openai`), split into `n_tier1` and `n_tier2`; the depth labels are the keys of `sequential` (`minimal`, `standard`, `deep`, `exhaustive`, `extreme`; for `deepseek`, `thorough` in place of `deep` and `maximum` added; for `openai`, `low` added and no `extreme`); the sample counts are the keys of `parallel` (`1`, `3`, `5`, `9`); `timestamp` `2026-03-11` to `2026-03-12`. `results/arc_paper_ii_combined.json` holds the `groq-qwen3` entry only.
- `results/arc_deepseek_results_20260121_175028.json`: `model` `deepseek-reasoner`; `num_problems` `12`; `experiment_date` `2026-01-21`; token budgets `512`, `1024`, `2048` and `4096` (the `budget` of each `sequential` entry); sample counts `1`, `2` and `4` (the `N` of each `parallel` entry). Its `seq_endpoint_alpha`, 2.24, is the early estimate the author retracted on 17 March 2026, when it did not replicate in the cross-family study whose capability files are listed above, and the verdict written in its notes falls with it. In the March files the verdict block is written by the runner from a point estimate; it reads as support for `deepseek` (3.05) and `openai` (1.47), and the paper adopts neither. The one interpretable sequential fit is `gemini`: 0.49 by regression (standard error 0.20) and 0.59 by endpoint estimate (bootstrap interval -1.3 to 2.9), inconclusive.
- Each depth entry records its trial count in `n`. The result files do not name the provider model identifiers or the seeds. The runner names the identifiers it calls (`deepseek-reasoner`, `gpt-5.4`, `qwen/qwen3-32b`, `grok-4-1-fast-reasoning`, and for Gemini `gemini-3-flash-preview` first, with two fallbacks; which of the three answered is not in the file), and the trial counts, 54 for 18 problems and 90 for 30, are three repeats of each.

## What a new run is, and is not

A new run is a new collection. Model outputs are not deterministic and the providers' models change, so a new run is not expected to return the recorded numbers. The recorded files are kept unchanged beside any new ones, save by the figure script, which overwrites its own; run that in a copy. `scripts/regenerate_figure_15.py` makes no provider call: its figure is drawn from values written into the script, which sets no seed.

## What the record shows, and its limits

- One model of five, Gemini 3 Flash, gave a sequential exponent that can be read, and it is inconclusive: 0.49 by regression on the three levels with errors, 0.59 by endpoint, and 1.45 when the two levels without errors are kept. The first study's 2.24 is retracted.
- The sequential estimate was above the parallel one in the two models where both were read. The two arms share one setting, run twice, and exchanging those two runs reverses the order in each model, so the order is not established.
- In the first study, depth was the output limit of each call (512 to 4,096 tokens), and every parallel sample was held to 1,024. Cut-off responses alone could give the pattern it found.
- Two answer keys in the scripts are wrong: ARC11 (87; the answer is 88) and ARC39 (40; the count is 30; no reported run used it).
- The problems are written into the scripts, which name no source for them.
- The repository holds no model responses, so cut-off, failed and unread answers cannot be counted.
