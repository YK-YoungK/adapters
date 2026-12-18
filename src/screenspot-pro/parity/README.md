# ScreenSpot-Pro parity kit

**To reproduce the revised scores from the saved replies, follow the [offline rescoring instructions](../README.md#comparison-with-original-benchmark-parity).** That path needs no model calls.

The steps below are for a **fresh experiment**. The original and Harbor sides each send one independent request per screenshot using the same GPT4X client. The paired sanity check and three measured pairs require 316 calls in total. The optional access probe adds one. Preparation and the oracle use no model calls.

## 1. Prepare the toolchain and sample

Start in the adapters repository root on Linux, macOS or WSL with Git, uv 0.13.5 or newer, Docker and Compose v2. If using the exported Hugging Face evidence, start in a scratch copy of its root and use `cd reproduction/parity` for the first command. Start Docker before setup. Use a fresh checkout for a new experiment to keep previous evidence intact.

```bash
cd src/screenspot-pro/parity
bash setup.sh
source .venv/bin/activate
python prepare.py
```

Setup installs Python 3.12 and [Harbor 0.28.0 at the experiment commit](https://github.com/harbor-framework/harbor/tree/7092ff0baa2fc6a7f094b83306de7ab616d03f02). The job config uses schema v2 and requires this toolchain for reproduction. Harbor 0.27.0 rejected the config. The kit records the source hashes, adapter commit when available, dependencies, Docker images, and evaluator hashes in `runtime.json`. Run `bash setup.sh --check` to verify them.

Setup checks the [upstream evaluator](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/tree/dbe00114bc53a32c61c1a267786da85967710da8) and its model files by SHA-256. It fetches the pinned commit automatically if no matching local copy exists. To specify an existing checkout, set `SCREENSPOT_UPSTREAM` to its absolute path before setup.

Preparation validates all 1,581 English annotations and the selected screenshots against [dataset revision 210e78d3](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa). It generates the Harbor tasks and compares their images, targets, dimensions and reference boxes with the source records. The adapter’s `--split parity` selects the same 50 English tasks.

| Location | Contents |
| --- | --- |
| `manifest.json` | Frozen upstream and Harbor IDs, sample membership, input hashes and annotation-file hashes |
| `data/images/` | Full-resolution PNGs |
| `subsets/full/annotations/` | 50 original English benchmark records in their source files |
| `tasks/full/` | 50 generated Harbor tasks |
| `subsets/smoke8/`, `tasks/smoke8/` | Eight nested sanity tasks for both sides |

**Seed 42 controls sampling only.** The kit sorts source IDs and samples 50 without replacement, accepting a draw that covers all 12 domain and target-type combinations. It then draws eight of those 50 with the same generator, requiring all six domains and both target types. The main sample has 32 text and 18 icon targets. Its domain counts are Creative 13, Office 11, CAD 8, Dev 8, OS 6 and Scientific 4.

## 2. Check the separate verifier

```bash
python -c 'import json; print(*json.load(open("manifest.json"))["stages"]["smoke8"], sep="\n")'
python harbor_side.py smoke8 1 --oracle
```

Expect 8/8 and a passing `runs/smoke8/oracle-1/audit.json`. For complete oracle evidence, retain a separate full English job covering all 1,581 tasks. The [adapter README](../README.md) includes the full run commands.

## 3. Confirm the model and lock the protocol

Use a gateway and API key you are authorized to use. In zsh, `source ./key.zsh` prompts for the key without echoing it. In bash, use `read -rs -p 'Gateway API key: ' PARITY_API_KEY` followed by `export PARITY_API_KEY`.

The recorded experiment requested `deepseek-v4.1-flash` and received `deepseek-v4-1-flash-261017`. Confirm that the selected deployment still serves the expected **dated** response ID before locking. The route listing alone cannot confirm its backing revision.

```bash
export PARITY_BASE_URL=https://app.ppapi.ai/v1
export PARITY_MODEL=deepseek-v4.1-flash
export PARITY_SNAPSHOT=deepseek-v4-1-flash-261017
python client.py models
```

Optionally run `python client.py probe` for a single image request before locking. Inspect `vision-probe/` for the returned model and raw reply. This probe uses a generated image and is excluded from parity scores. If the historical snapshot is unavailable, document any replacement as a new experiment.

```bash
python client.py lock
```

`PARITY_MODEL` is the request route. `PARITY_SNAPSHOT` is the exact expected `response.model`. A dated route may serve as its own snapshot. Floating aliases cannot serve as snapshots. Every benchmark response must match the locked snapshot, including responses recovered from traces. The client records the endpoint, sample digest, source hashes, timeout, runtime and generation settings in `protocol.json`.

## 4. Run the pairs

Each command runs the original evaluator, runs Harbor, and checks both sides for identical inputs and complete trial coverage.

```bash
bash pair.sh smoke8 1
```

Inspect at least one text and one icon case in `runs/smoke8/original-1/traces/` and `runs/smoke8/harbor-1/traces/`. Compare the target, screenshot digest, raw reply and score.

```bash
bash pair.sh full 1
```

Check for 50 scores on each side and investigate systematic disagreements, format failures and unexpected zeros before scaling up.

```bash
bash pair.sh full 2
bash pair.sh full 3
python report.py finish
```

Requests are independent across sides and repetitions. On interruption, preserve the evidence and diagnose the operational failure. Repeating a command with `--resume` reuses completed replies from that specific side and repetition under the same protocol. Failed Harbor trial directories are preserved. A network failure after submission may still incur a charge. Use a fresh checkout for any change to the settings, code or deployment.

### Matched inputs and scoring

- The original harness uses the full-resolution PNG and English instruction from the pinned evaluator. Harbor reads the corresponding image at `/workspace/screenshot.png` and extracts the English target from the generated instruction.
- Both sides use the upstream `GPT4XModel.ground_only_positive` prompt and original-size RGB PNG/base64 encoding, image first, with no image-detail override. Each request uses temperature 0, max_tokens 2048, a 240-second timeout, one turn, no tools and no automatic retries. The kit checks request and input hashes.
- The original client wraps both upstream coordinate extractors. The separate Harbor verifier implements the same extension. Both permit zero or more ASCII spaces **after commas**, as in `[[0.2, 0.3, 0.6, 0.7]]` or `[[0.4, 0.5]]`. All raw replies remain unchanged. The pinned upstream parser alone requires compact syntax.
- A parsed point takes precedence over a box. Otherwise the evaluator uses the box center. Inclusive point-in-box scoring and the original labels remain unchanged. A completed empty or malformed reply earns zero as `wrong_format`. Missing artifacts, broken verifier inputs and failed trials invalidate the run.
- The original metric is `official.json` → `metrics.overall.action_acc`. Harbor uses the mean of verified binary rewards on the same IDs. The report checks classification counts against individual verifier diagnostics.

### Run one independent Harbor job

For a standalone Harbor job, complete steps 1–3 in a fresh working directory. Keep the parity environment active and run from this directory. The YAML's `model_name` must match the locked request route. An independent run can make **50 additional model calls**. Skip this command when reproducing the saved results or using the paired runner above.

```bash
PYTHONPATH="$PWD" harbor run -c config.yaml --yes
```

The config uses `tasks/full/` and the frozen manifest. It writes a job under `runs/standalone/` with each trial's raw trace in `agent/<task_id>.json` and submitted text in `artifacts/workspace/prediction.txt`.

## 5. Report and stage for review

Inspect `report/README.md`, `report/parity_experiment.json` and `report/comparison.json`. The six `report/results_collection/result_{original,harbor}_runN.json` files are byte-for-byte copies of the original evaluator's `official.json` and Harbor's `job/result.json` for each measured run. Derived summaries are in `report/score_summaries/result_{original,harbor}_trialN.json`.

The model field identifies the checked response snapshot. The notes retain the requested route. Each side reports the arithmetic mean of three accuracies on the 0–1 scale and sample standard deviation divided by √3. The run ranges must overlap, including equality. The per-task MSE averages squared differences between original and Harbor success rates across the three runs for each task.

If the ranges do not overlap, the command writes the evidence and exits with a failure status. Follow [the adapter guide](https://github.com/harbor-framework/adapters/blob/main/docs/adapters.mdx) to diagnose infrastructure errors, inspect trajectories and compare task-level disagreements in both directions. Low absolute accuracy limits the conclusions even when the ranges overlap.

Set `PARITY_ORIGINAL_FORK` to a commit-pinned reproduction URL and `PARITY_HF_PR` to the actual Hugging Face PR once available. The dataset link defaults to [harbor-datasets PR #377](https://github.com/harbor-framework/harbor-datasets/pull/377) and can be overridden with `PARITY_DATASET_PR`. Rerun `python report.py finish` after updating links.

```bash
python report.py stage --full-oracle-job /absolute/path/to/completed-English-oracle-job
```

The kit requires perfect verified rewards for the exact 1,581 English annotation IDs when staging a full oracle job. Omit the flag for a partial local draft. The default destination is `report/evidence/adapters/screenspot-pro/`. Use a fresh `--output` when restaging. Review and upload only the staged evidence. It includes the protocol, manifest, returned identity, smoke and measured runs, summaries, and reproduction scripts. The reproduction package includes the required dependency pins in `uv.lock`. Virtual environments, caches, temporary `.lock` files and Finder metadata stay out of the bundle.
