# ScreenSpot-Pro → Harbor Adapter

## Overview

This adapter converts the official [ScreenSpot-Pro dataset](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) into one Harbor task per screenshot and grounding instruction. The pinned dataset contains **1,581 tasks** across 26 annotation files covering 23 professional applications and three operating-system interfaces. English is the default. Chinese instructions are available with `--language cn`, generating the same 1,581 examples as a separate language configuration. No examples are excluded.

The adapter preserves the original screenshots, instruction text, bounding boxes and inclusive point-in-box scoring. It adds a file-based response interface and a separate verifier. Both parity parsers allow spaces after commas. The [parity results](#comparison-with-original-benchmark-parity) use the saved responses from the December 2026 runs.

## What is ScreenSpot-Pro?

[ScreenSpot-Pro](https://gui-agent.github.io/grounding-leaderboard/) evaluates whether a vision model can locate a UI element described by an instruction in a high-resolution screenshot. It covers development, creative tools, CAD, scientific applications, office software, and operating-system interfaces. It is a static screenshot benchmark, so executing the applications depicted in the screenshots is unnecessary. See the [paper](https://arxiv.org/abs/2504.07981) and [original evaluation repository](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding).

Each prediction resolves to a normalized click point. A task earns reward `1` when the point lies inside the annotated bounding box, including its boundary, and `0` otherwise. The mean task reward is the upstream overall `action_acc` (micro-average). Multiply by 100 for percentage accuracy. The dataset contains 977 text targets and 604 icon targets.

## Adapter Features

- Downloads from the official Hugging Face repository at a pinned revision, with caching and an offline local-directory option.
- Generates stable language-prefixed task IDs from original annotation IDs, such as `en-android-studio-macos-0`.
- Uses the upstream positive-grounding prompt with file instructions for Harbor agents. The agent writes its raw response to `/workspace/prediction.txt`.
- Copies the screenshot at its original resolution into the container. Ground-truth annotations and oracle answers remain outside the environment build context.
- Uses the upstream inclusive, normalized point-in-box criterion, with no IoU threshold, padding, rounding of target bounds, or coordinate clamping.
- Creates a deterministic oracle from the center of each reference bounding box. No model calls or GPU are needed for generation or oracle verification.
- Includes a Docker oracle configuration and a custom parity agent, [`screenspot-gpt4x@1.0.0`](parity/harbor_side.py). It reads the task image and target, calls the same GPT4X client as the original evaluator and saves the unedited reply for grading.

## Generated Task Structure

```text
screenspot-pro/
└── en-android-studio-macos-0/
    ├── task.toml
    ├── instruction.md
    ├── environment/
    │   ├── Dockerfile
    │   └── screenshot-en-android-studio-macos-0.png
    ├── solution/
    │   ├── solve.sh
    │   └── answer.txt
    └── tests/
        ├── Dockerfile
        ├── test.sh
        ├── verify.py
        ├── expected-en-android-studio-macos-0.json
        └── UPSTREAM_LICENSE
```

The build inputs include the task ID because packed tasks share a timestamp. This avoids [Docker cache collisions](https://github.com/harbor-framework/harbor/issues/3827) between equal-size files. The runtime path remains `/workspace/screenshot.png`. Harbor transfers `/workspace/prediction.txt` to the separate verifier. It writes diagnostics to `/logs/verifier/result.json` and publishes `/logs/verifier/reward.txt` only after grading a valid reference annotation.

## Run Evaluation / Harness

All commands below start at the **adapters repository root** unless specified. Generate the tasks as shown under Usage, then run with Harbor 0.28.0 and Docker.

```bash
# One trial
harbor trial start -p datasets/screenspot-pro/en-android-studio-macos-0 -a oracle

# Full English oracle
harbor run -c src/screenspot-pro/run_screenspot-pro.yaml
```

Expect 1,581 valid rewards of one and no errors under `jobs/`. The [previous separate-verifier oracle](https://huggingface.co/datasets/YK-YoungK/screenspot-pro-parity-experiments/tree/bc0de4731dae6eea7bfbcb6e208d2a044c0edfcb/adapters/screenspot-pro/oracle) passed all tasks before the parser and packed-file changes. Regenerate old task directories before checking the revised template. Registry publication is pending.

## Usage: Create Task Directories

```bash
uv sync --project src/screenspot-pro --locked
uv run --project src/screenspot-pro screenspot-pro --output-dir datasets/screenspot-pro

# Frozen English parity sample in its own directory
uv run --project src/screenspot-pro screenspot-pro --split parity --output-dir datasets/screenspot-pro-parity

# Select original IDs or generated directory IDs
uv run --project src/screenspot-pro screenspot-pro --output-dir datasets/screenspot-pro-selected \
  --task-ids android_studio_macos_0 en-inventor-windows-60

# Use a local dataset and Chinese instructions
uv run --project src/screenspot-pro screenspot-pro --dataset-dir /path/to/ScreenSpot-Pro \
  --language cn --output-dir datasets/screenspot-pro-cn
```

Use the official dataset layout with `annotations/*.json` and `images/`, retaining upstream relative image paths.

| Flag | Purpose |
|------|---------|
| `--output-dir` | Destination for generated task directories. |
| `--split {full,parity}` | Default `full`. The `parity` split selects the 50 English IDs in [manifest.json](parity/manifest.json) before `--task-ids` or `--limit`. |
| `--limit` | Generate the first N tasks in deterministic order after task selection. |
| `--overwrite` | Replace existing selected task directories. |
| `--task-ids` | Select original annotation IDs or generated directory IDs. |
| `--language {en,cn}` | Select the upstream English or Chinese instruction. Default `en`. |
| `--dataset-dir` | Use a local official dataset root instead of downloading. |
| `--cache-dir` | Set the Hugging Face download cache location. |
| `--revision` | Override the pinned Hugging Face dataset revision. |

## Comparison with Original Benchmark (Parity)

| Agent | Model | Metric | Runs | Dataset Size | Original (mean ± SEM) | Harbor (mean ± SEM) |
| --- | --- | --- | ---: | --- | ---: | ---: |
| screenspot-gpt4x@1.0.0 | deepseek-v4-1-flash-261017 | action_acc | 3 | 50/1,581 (3.16%) | 0.060000 ± 0.020000 | 0.033333 ± 0.017638 |

**Offline replay.** We rescored all 300 [saved replies](https://huggingface.co/datasets/YK-YoungK/screenspot-pro-parity-experiments/tree/bc0de4731dae6eea7bfbcb6e208d2a044c0edfcb/adapters/screenspot-pro) with both parsers. The archived scores use the strict [upstream parser](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/dbe00114bc53a32c61c1a267786da85967710da8/models/gpt4x.py#L270-L297). Accepting spaces after commas made 189 more boxes scorable. Original `wrong_format` counts fell from 100 to 5 of 150 and Harbor counts from 99 to 5 of 150. All ten remaining failures were empty replies that reached the token limit. No new inference was used.

The original runs scored **4, 4, 1** out of 50 and Harbor scored **3, 0, 2**. The ranges [0.02, 0.08] and [0.00, 0.06] overlap. The per-task mean squared difference between three-run success rates was 0.02666667. Only 14 of 300 replies succeeded, including just one icon hit per side. This limits how much the range overlap tells us about equivalence.

The December 9–10 runs used [Harbor 0.28.0](https://github.com/harbor-framework/harbor/tree/7092ff0baa2fc6a7f094b83306de7ab616d03f02), the [pinned evaluator](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/tree/dbe00114bc53a32c61c1a267786da85967710da8) and [dataset revision 210e78d3](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa). Seed 42 selected the English tasks across six domains and two target types. Each side independently sent one full-resolution image and the same GPT4X prompt per task, with temperature 0, 2,048 maximum tokens, a 240-second timeout, no tools and no retries. The archived protocol used the alias `deepseek-v4.1-flash`. All 300 responses returned the dated ID in the table.

### Reproduce the scores without model calls

Use a fresh output directory. The download selects only the measured runs. The upstream Python modules import PyTorch and Transformers even for scoring. No model weights, API key or Docker daemon are needed.

```bash
cd src/screenspot-pro
uv run hf download YK-YoungK/screenspot-pro-parity-experiments --repo-type dataset \
  --revision bc0de4731dae6eea7bfbcb6e208d2a044c0edfcb \
  --include 'adapters/screenspot-pro/original_parity/*' \
  --include 'adapters/screenspot-pro/harbor_parity/*' \
  --exclude '*/.DS_Store' --exclude '*/.lock' --local-dir ../../tmp/saved
uv run python parity/paths.py
uv venv --python 3.12 ../../tmp/replay-env
uv pip install --python ../../tmp/replay-env/bin/python --torch-backend cpu \
  torch==2.10.0 transformers==5.5.4 openai==2.24.0 pillow tqdm
../../tmp/replay-env/bin/python parity/rescore.py ../../tmp/saved/adapters/screenspot-pro \
  --output ../../tmp/rescored
```

[`rescore.py`](parity/rescore.py) verifies the archived protocol, task and request hashes, original reports, Harbor artifacts and dated response IDs. It checks both scorers on every reply and writes `metric.json`, `comparison.json`, token counts in `usage.json` and six rescored summaries under `score_summaries/`. Following the [Hugging Face submission format](https://huggingface.co/datasets/harborframework/parity-experiments), `results_collection/result_{original,harbor}_run{1,2,3}.json` contains byte-for-byte copies of the native reports. The original evaluator writes `official.json` and Harbor writes `job/result.json`. Both preserve their historical strict-parser scores. For **new** paired runs, see the [parity kit](parity/README.md).

[Adapter PR #94](https://github.com/harbor-framework/adapters/pull/94) · [Dataset PR #377](https://github.com/harbor-framework/harbor-datasets/pull/377) · [Original run code in the adapter fork](https://github.com/YK-YoungK/adapters/tree/990b8c279c05dcb3fe8819d84dfb95a3feaf0136/src/screenspot-pro/parity) · [Hugging Face parity PR #380](https://huggingface.co/datasets/harborframework/parity-experiments/discussions/380) · [Rescored results and oracle evidence](https://huggingface.co/datasets/YK-YoungK/screenspot-pro-parity-experiments/tree/89148829a7aec2780548368aa1af051c843eaa29/adapters/screenspot-pro)

## Notes & Caveats

- The 1,581 generated English tasks occupy about 3.37 GB of file contents. Allow additional space for the source cache, containers and logs. Use `--limit 3` for a small check.
- The 1,581-task count comes from the pinned annotation JSON files. The dataset's `eval.yaml` description lists 1,585 in error. English and Chinese are alternative language configurations of the same examples, not independent benchmark splits.
- Harbor instructions include screenshot and submission paths and explain the permitted spaces. The parity client extracts the verbatim English target and rebuilds the upstream prompt on each side. General CLI agents may use different system prompts, tools and image handling.
- Both parsers accept compact or spaced normalized boxes (`[[0.25, 0.50, 0.30, 0.55]]`) and points (`[[0.275,0.525]]`). The sole extension to upstream syntax is optional ASCII spaces after commas, so default JSON serialization works. Spaces before commas, tabs, signs and scientific notation remain unsupported. A parsed point takes precedence over a box. Otherwise scoring uses the box center. Missing or malformed answers earn zero. Invalid verifier assets leave the trial unscored.
- [Upstream issue #32](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/issues/32) reports label errors. In `blender_windows_19` the X-axis request points to the green Y arrow. In `matlab_macos_41` the font-weight request points to FontSize. In `inventor_windows_60` the redo request points to the Undo dropdown. `pycharm_macos_36` and `pycharm_macos_69` share an image and instruction but have different boxes. The adapter retains the pinned annotations.
- `inventor_windows_60` has the upstream bounding box `[135,-1,151,19]`. It is retained unchanged, including the negative top edge. The oracle submits the valid center point because signed box coordinates are unsupported. Clamping would change the benchmark's grading rule.
- Source-platform metadata describes the screenshot, not the execution container. All tasks use Linux containers. Windows/macOS applications do not need to be installed. Annotation values are retained even where upstream prose or tables differ.
- Only positive grounding with the upstream `instruction` style is adapted. No synthetic negative examples or alternative instruction variants are generated. No official positive examples are excluded.
- Dataset downloads use an immutable revision by default. Supplying `--revision` or `--dataset-dir` changes the input provenance. Record the chosen revision/source when reporting results. Remote revisions resolve to a commit recorded in task metadata. Local inputs are marked `local-unverified` because the adapter cannot attest their origin.
- Ground truth stays in `tests/` and `solution/`. The agent build context contains only the screenshot and runtime setup.
- The upstream code and dataset are MIT licensed. Adapted prompt/parser code retains upstream attribution. See the upstream repository's [license](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/dbe00114bc53a32c61c1a267786da85967710da8/LICENSE).

## Installation / Prerequisites

Generation requires Python 3.11+ and uv. The reference run configuration uses Harbor 0.28.0 and Docker with Compose v2. Generation, oracle runs and offline rescoring do not require a model API key.

```bash
# From the adapters repository root
uv sync --project src/screenspot-pro --locked
uv run --project src/screenspot-pro screenspot-pro --help
uv run --project src/screenspot-pro python -m unittest discover -s src/screenspot-pro/tests -v
python scripts/validate_adapter.py screenspot-pro

# Optional integration test with Harbor on PATH and Docker running
SCREENSPOT_TEST_HARBOR=docker uv run --project src/screenspot-pro python -m unittest discover \
  -s src/screenspot-pro/tests -p test_harbor.py -v
```

Install the matching CLI with `uv tool install harbor==0.28.0` if needed. The integration test checks four separate-verifier trials, including a deliberately damaged reference file.

## Troubleshooting

- **Docker unavailable:** generate tasks locally, then regenerate or transfer them to a Docker-capable machine and run the oracle commands above. Local structural checks do not establish Docker runtime success.
- **Download failure:** retry with a writable `--cache-dir`, or download the pinned official dataset on a connected machine and supply `--dataset-dir`.
- **Missing images:** ensure `--dataset-dir` points to the root containing both `annotations/` and `images/`, with original subdirectories intact.
- **Existing tasks:** use a clean output directory or `--overwrite` when regenerating after code/data changes. Keep languages and subsets in separate directories to avoid accidentally evaluating a mixed set.
- **Zero reward:** inspect `/logs/verifier/` in the Harbor trial output and the agent's `/workspace/prediction.txt`. Check coordinate syntax and normalized coordinates, including whether an image-viewing tool resized the screenshot.
- **Task selection fails:** use the original ID from annotation JSON, or the generated language-prefixed directory ID. Verify that the selected language matches the prefix.

## Citation

```bibtex
@article{li2025screenspotpro,
  title={ScreenSpot-Pro: GUI Grounding for Professional High-Resolution Computer Use},
  author={Li, Kaixin and Meng, Ziyang and Lin, Hongzhan and Luo, Ziyang and
          Tian, Yuchen and Ma, Jing and Huang, Zhiyong and Chua, Tat-Seng},
  year={2025},
  eprint={2504.07981},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2504.07981}
}
```

## Authors & Contributions

The original benchmark is by Kaixin Li, Ziyang Meng, Hongzhan Lin, Ziyang Luo, Yuchen Tian, Jing Ma, Zhiyong Huang, and Tat-Seng Chua. This Harbor adapter is maintained by [Kai Yang](mailto:yangkai@umich.edu). Report adapter issues and contributions in [harbor-framework/adapters](https://github.com/harbor-framework/adapters).
