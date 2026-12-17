# ScreenSpot-Pro parity kit

Run the 50-task English experiment from PR #94 under your existing `src/screenspot-pro` checkout. The two sides call the same upstream GPT4X grounding method, independently, once per screenshot. Your team requested **DeepSeek V4.1 Flash** for these runs. The public PR originally proposed GPT-6 Luna. The model ID selected for your 2077 account is saved in the experiment record.

## 1. Start from your Mac checkout

Open a fresh **zsh** terminal in the adapters repository. Start Docker Desktop. You need Git, Docker Compose v2, uv and an internet connection for the initial dependencies and screenshots. The Harbor version tested uses Python 3.12 and requires uv 0.13.5 or newer. 

Download both [screenspot-pro repo](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding) and the `screenspot-pro-parity-kit` into `src/screenspot-pro`.

```zsh
cd screenspot-pro-parity-kit
bash setup.sh
source .venv/bin/activate
python prepare.py
```

Expect the branch name `screenspot-pro-adapter`. If your browser expanded the ZIP, copy the **contents** of the extracted folder into `.parity` so that `setup.sh` is at `.parity/setup.sh`. Use one fresh kit directory for this experiment. The kit ignores its own files in Git. It keeps the dataset, toolchain, manifest and results under that directory. Docker manages its own images.

Setup looks for the ScreenSpot-Pro GitHub checkout you already downloaded, including nested directories. If you need to choose a particular copy, export `SCREENSPOT_UPSTREAM` as its absolute path before setup. The original evaluator and its two required model source modules are checked against commit `dbe00114bc53a32c61c1a267786da85967710da8`. If the local repo has changed, setup materializes that commit in the private toolchain. Your original checkout stays on its current revision. Harbor main is cloned separately, installed and recorded with its exact SHA. Run `bash setup.sh --check` to verify the captured runtime.


## 2. Inspect the frozen sample and test Docker

The source-code repo contains the evaluator. The screenshot and annotation files come from the official Hugging Face dataset. Preparation verifies the pinned objects at `210e78d3844251110bff86c95835ebd37a6930fa`, reads all 1,581 English annotations, and fetches the 50 selected PNGs. It generates matching Harbor tasks using the branch adapter and verifies the images, targets, image dimensions and gold boxes.

[Official dataset](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa) · [Original evaluator](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/blob/dbe00114bc53a32c61c1a267786da85967710da8/eval_screenspot_pro.py)

| Location                           | Contents                                                     |
| ---------------------------------- | ------------------------------------------------------------ |
| `manifest.json`                    | Frozen source IDs and Harbor task names, split membership, input hashes, per-stage annotation-file hashes |
| `data/images/`                     | Original selected full-resolution PNGs                       |
| `subsets/full/annotations/`        | 50 unchanged upstream English benchmark records in their original annotation files |
| `tasks/full/`                      | 50 generated Harbor tasks                                    |
| `subsets/smoke8/`, `tasks/smoke8/` | Same eight sanity tasks on the two sides                     |

The seed is **42**, chosen for this kit. We sort the original IDs and sample 50 without replacement, accepting a draw that includes all 12 domain-by-target combinations. We then draw eight of those 50 with the same generator, requiring all six domains and both target types. The main sample has 32 text and 18 icon targets. Its domain counts are Creative 13, Office 11, CAD 8, Dev 8, OS 6 and Scientific 4. The shipped manifest lets you check the exact selection before inference.

```zsh
python -c 'import json; print(*json.load(open("manifest.json"))["stages"]["smoke8"], sep="\n")'
python harbor_side.py smoke8 1 --oracle
```

The oracle is a Docker preflight and uses zero model calls. Expect 8/8 and a passing `runs/smoke8/oracle-1/audit.json`. The official English dataset has 1,581 tasks. Keep the separate full English oracle job already cited in the adapter PR for the upload stage. A smoke oracle documents only those eight tasks.

## 3. Enter your key in zsh and test image access

Run `source ./key.zsh` on its own. Paste the **ScreenSpot-Pro** key when prompted and press Return. Input is hidden. The key remains in this terminal's environment. On a fresh shell, source the venv and `key.zsh` again.

```zsh
source ./key.zsh
```

```zsh
export PARITY_BASE_URL=https://app.ppapi.ai/v1
export PARITY_MODEL=deepseek-v4.1-flash
export PARITY_SNAPSHOT="$PARITY_MODEL"
python client.py models
```

Use the dedicated endpoint from the team if they provided one. The default model spelling above is the one you reported. Compare it with the listings for **this** key. Gateways can label the same family differently, including `deepseek-v4.1-flash`. If you see a different spelling, confirm that exact deployment with the team and export it as `PARITY_MODEL`. The kit sends the string you choose.

Optional single-request access test:

```zsh
python client.py probe
```

This sends a small generated image and scores the predicted location of a colored rectangle. It uses the benchmark prompt and image interface and is excluded from all reported scores. You can run it before locking a snapshot. A 403 here prints the gateway error body and request ID when available. A successful call that misses the rectangle is reported as a failed grounding check. Inspect `vision-probe/` to distinguish access errors, output-format issues and a model miss. The probe cannot rule out an image-size limit on real benchmark screenshots. If you need help with a 403, give the issuing team the returned error, requested route, request ID and time zone. They can check Usage Logs. Avoid running the whole smoke stage just to reproduce an access error.

[2077 quick start](https://www.ppapi.ai/blogs/quick-start) · [2077 usage logs](https://app.ppapi.ai/usage-logs)

Lock the protocol before the benchmark calls:

```zsh
python client.py lock
```

For a dated deployment ID, the kit can reuse the model ID as the snapshot. For either undated V4.1 alias above, it prompts for the fixed backing revision confirmed by 2077 or the team. A release date from a public catalog does not identify your token's backing deployment. You can also set `PARITY_SNAPSHOT` directly. The model ID, snapshot, endpoint, dependency and image versions, sample digest, agent implementation hashes, timeout, and the shared request settings go in `protocol.json`. The first benchmark response fixes the returned model identifier for comparison across runs. 

## 4. Run the original and Harbor sides in pairs

Each command runs original inference and scoring, then the Harbor job and audit, and then cross-checks their requests and coverage.

```zsh
bash pair.sh smoke8 1
```

Inspect the two 8-task results before proceeding. Check a text and an icon case in `runs/smoke8/original-1/traces/` and `runs/smoke8/harbor-1/traces/`. Compare the target, PNG digest, generated reply and score. A malformed completed model reply is scored through the benchmark parser on both sides. Operational failures such as missing predictions, API errors, Docker failures or broken verifier inputs must be diagnosed.

```zsh
bash pair.sh full 1
```

Verify that this first pair produced 50 scored tasks per side. Check any systematic disagreements, output-format failures and unexpected zeros before running the other two pairs.

```zsh
bash pair.sh full 2
bash pair.sh full 3
python report.py finish
```

Here `full` means the 50-task parity sample. Requests are fresh across sides and repetitions, including the eight tasks reused in the main sample. No model trajectories are shared across the two harnesses. The planned experiment uses **316 model calls**: 8 × 2 for sanity and 50 × 2 × 3 for the measured runs. The optional diagnostic adds one. Actual cost is available in 2077 Usage Logs.

If a run is interrupted, inspect the error and correct the operational issue first. With the same locked route, image settings and code, run the same stage with `--resume`, for example `bash pair.sh smoke8 1 --resume`. Completed responses in that specific side and repetition are reused; Harbor preserves failed trial directories when recovering. A network failure after submission could still have consumed a request. Retain traces from genuine model misses. If you need to alter model, prompt, resolution or settings after a failed diagnostic, keep the prior evidence and use a fresh experiment directory for the new configuration.

### What is matched

|                  | Original                                                     | Harbor                                                       |
| ---------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Input            | Original PNG and English instruction passed by the pinned evaluator | PNG downloaded from the running task at `/workspace/screenshot.png`; exact English target read from the generated instruction |
| Inference        | Upstream `GPT4XModel.ground_only_positive`, explicit requested route, shared 2077 client | Same upstream method and client, one turn, zero tools        |
| Image and prompt | Upstream full-size RGB conversion and PNG/base64 encoding. System and user prompt, image-first ordering, no explicit image-detail override, temperature 0, max_tokens 2048 | Same; hashes of the complete call payload, original image, transmitted PNG and English target are recorded |
| Submission       | Official model response dictionary with raw text and upstream-parsed point | Unedited raw model text written to `/workspace/prediction.txt` and handed to the separate verifier |
| Score            | `official.json → metrics.overall.action_acc`                 | Audited binary verifier rewards averaged over the identical IDs |

The common transport supplies the team endpoint/key and logs the actual request and response. The original harness retains its task loop, English/positive/`instruction` selection, parsing and evaluation. A completed string without a parseable coordinate is an ordinary `wrong_format` result. Upstream accepts its strict compact double-bracket box and point syntaxes. It uses a parsed point when present, otherwise the box center. Success includes the edge of the normalized ground-truth box. The kit preserves the exact raw reply throughout; a model miss can legitimately score zero.

## 5. Report and stage for review

Open `report/README.md`, `report/parity_experiment.json` and `report/comparison.json`. The six run summaries live in `report/results_collection/`. For each side the kit reports three run accuracies on the 0–1 scale, their arithmetic mean, and sample standard deviation divided by √3. Step 5 requires the observed min–max run ranges to overlap, including equality. The proposal's additional MSE averages over the 50 tasks the squared difference between that task’s three-run original and Harbor success rates. The report retains all the per-task rates.

If the ranges do not overlap, the command still writes the evidence and exits with a failure status. Follow the Step 5 diagnostics. Check infrastructure errors first, inspect trajectories and per-task disagreements in both directions, then check whether the same tasks repeatedly differ and whether variance is concentrated in a few cases. Retest specific issues symmetrically and preserve evidence. A small MSE does not establish the guide’s range criterion.

For Step 7, stage a local evidence tree:

```zsh
python report.py stage
```

The default destination is `report/evidence/adapters/screenspot-pro/`. For complete oracle evidence, pass `--full-oracle-job /absolute/path/to/your/completed-English-oracle-job`. The kit checks for 1,581 distinct English tasks with perfect verified rewards. Use `--output report/evidence-v2` when restaging. Provide real links via `PARITY_ORIGINAL_FORK`, `PARITY_DATASET_PR`, and `PARITY_HF_PR` as they become available, then rerun `finish`. Use the dedicated original reproduction fork for the original harness code and README instructions. 
