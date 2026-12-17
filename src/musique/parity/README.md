# Run the MuSiQue parity experiment

The maintainer approved 24 dev question IDs and requested **DeepSeek 4.1 Flash** in the final reply. Each side makes one independent chat-completions call for each Ans example and each of the two Full examples. The original runner reads official JSONL. The Harbor runner reads the generated task through Harbor, writes the model result to the container, and invokes the adapter’s separate verifier and post-run audit. The same host-side Python client and request settings serve both sides.

## 1. Extract under your existing adapter

Download both [musique repo](https://github.com/StonyBrookNLP/musique) and the `musique-parity-kit` into `adapters/src/musique`.

```bash
cd musique-parity-kit
bash setup.sh
source .venv/bin/activate
```

The branch check expects `musique-adapter`. The kit detects the upstream repository by looking for `../*/evaluate_v1.0.py`, so a renamed ZIP extraction also works. If you have multiple copies, set `export MUSIQUE_UPSTREAM="/absolute/path/to/adapters/src/musique/MuSiQue"` before setup. It checks the upstream evaluator and all metrics against the vendored revision `922ac98f19a201998dbdae6d7f2887a5258dbdeb`.

Setup installs from a fresh checkout of Harbor main into this work directory and freezes its SHA, installed packages, Docker base image and adapter revision in `runtime.json`. Both runners use that environment. Repeat jobs check the recorded environment. The ZIP includes a local `.gitignore`. All scripts, task inputs, reports and job logs live under `src/musique/.parity/`. Docker images are managed by your Docker installation.

## 2. Freeze the dev subset before spending

```bash
python prepare.py
python -c 'import json; m=json.load(open("manifest.json")); print(*m["stages"]["full"], sep="\n")'
```

If you already have the two official files in a different folder, export `MUSIQUE_DATA_DIR` with that directory before running `prepare.py`. A source-code clone alone may have no downloaded dataset. Preparation can obtain the two dev JSONLs (about 90 MB) and verifies both against the branch’s SHA-256 pins. It can fall back to the official Drive archive. Names are `musique_ans_v1.0_dev.jsonl` and `musique_full_v1.0_dev.jsonl`. The source files may remain under your upstream clone.

The full dev split has 2,417 distinct IDs and 7,251 records. The proposal leaves the random seed and stratum sizes open. The kit ranks IDs within each hop count by SHA-256 using seed `musique-pr79-dev-v1`. It takes eight each for 2, 3 and 4 hops. Each selected ID yields exactly one Ans record and the two distinct Full contexts. The shipped manifest lists all 24 IDs, 72 task slugs, source row numbers, checksums and expected prompt digests. Its SHA-256 is `9791b0832ba0d26c3d7faf05e93196a666b293052611d14b0b77652d1b7914c5`. Preparation recomputes it from the source files.

| Work directory                     | Contents                                                     |
| ---------------------------------- | ------------------------------------------------------------ |
| `subsets/full/{ans,full}.jsonl`    | Original selected dev records, in upstream order (24 Ans and 48 Full) |
| `tasks/full/`                      | 72 generated Harbor task directories created with the branch’s adapter |
| `subsets/smoke9/`, `tasks/smoke9/` | Three IDs, one per hop count, with all nine contexts         |
| `subsets/smoke3/`, `tasks/smoke3/` | A fourth ID and its three contexts, disjoint from the first nine |

The recorded `full` **stage** means the whole 72-task parity sample. Both dataset **variants**, Ans and Full, are present in every stage. The balanced sample supports a conclusion about these 24 IDs; its distribution differs from that of the whole dev split.

For each record, preparation constructs the original prompt from the question and all paragraphs, retaining original indices, titles, text and order. It compares the UTF-8 bytes against the generated Harbor instruction. Full partners are answered in separate model contexts. The agent does not receive the support flags, answer, aliases, decomposition, other partner or oracle solution. The Ans prompt follows the branch’s instruction to set answerability true.

One optional local Docker check uses zero model calls. It also produces a small, clearly labeled oracle evidence directory. The PR already reports a dev-wide oracle. Retain those prior full logs for submission.

```bash
python harbor_run.py smoke9 1 --oracle
```

Expected result: a passed audit, nine audited trials and 1.0 for every official metric. Keep `--oracle` off model runs.

## 3. Identify the 2077 route and fix its snapshot

Execute these commands in **Bash** so the key stays out of shell history. Use the base URL in the team’s message if they gave you a dedicated deployment. The current public Harbor guide and the gateway’s quick start give the following OpenAI-compatible base URL.

```bash
export PARITY_BASE_URL=https://app.ppapi.ai/v1
printf '2077 API key: ' && read -rs PARITY_API_KEY
echo
export PARITY_API_KEY
python client.py models
```

The public catalog lists `deepseek-v4.1-flash`. Use the exact DeepSeek **V4.1 Flash** route authorized for your key. If a dated route is enabled, use it for `PARITY_MODEL` and `PARITY_SNAPSHOT`. If the gateway exposes a floating alias, use the actual route for `PARITY_MODEL` and obtain the fixed backing revision from the team. The model list confirms access and the response model field is recorded, but either can be just the alias. 

```bash
# read -rp 'Exact 2077 route from the list or team: ' PARITY_MODEL
# read -rp 'Dated deployment or team-confirmed fixed snapshot: ' PARITY_SNAPSHOT
# export PARITY_MODEL PARITY_SNAPSHOT
export PARITY_MODEL='deepseek-v4.1-flash'
export PARITY_SNAPSHOT="$PARITY_MODEL"
python client.py lock
```

This saves `protocol.json` with the agent version, endpoint, model and snapshot, one-turn instructions, zero tools, temperature 0, 65536 output-token budget, 480-second HTTP timeout and package/image revisions. The model returns a JSON object. Both sides add the same system message explaining that their wrapper writes it to the expected file. Switching prompts or decoding parameters creates a different experiment. From a new shell, activate the same venv and re-export the key and exactly the same model variables.

[Harbor 2077 instructions](https://github.com/harbor-framework/adapters/blob/main/src/parity_api_instructions.md) · [2077 quick start](https://www.ppapi.ai/blogs/quick-start) · [2077 model catalog entry](https://www.ppapi.ai/deepseek/deepseek-v4.1-flash)

## 4. Run both sides in pairs

In each pair, the script runs original inference and official scoring, then Harbor inference, verification and audit. It checks coverage, context identity and request equality. Run the first command and inspect its scores, traces and any infrastructure errors before proceeding to the next group.

```bash
bash pair.sh smoke9 1
```

Compare a couple of `runs/smoke9/original-1/traces/` and `runs/smoke9/harbor-1-traces/` files and the saved predictions. Each model input should contain the complete question and paragraphs, and each output should have the right ID, a short answer, a list of indices, and a boolean. Inspect one Full positive/negative pair so you see both contexts. After the first nine, run the additional three on both sides, then do the first full pair.

```bash
bash pair.sh smoke3 1
bash pair.sh full 1
```

At this point each side should have 24 Ans predictions, 48 Full predictions, and eight variant-specific scores. Inspect meaningful disagreements and errors before incurring the two remaining pairs.

```bash
bash pair.sh full 2
bash pair.sh full 3
python report.py finish
```

These are **456 planned model requests** before retries or separately approved diagnostics. Sanity uses 12 × 2 = 24. The main experiment uses 72 × 2 × 3 = 432. Every main repetition uses new responses from both sides, including for IDs seen in sanity runs. The original runner reads upstream records independently for each repeat. Harbor runs one sample per task per job. The sample stays fixed across the six formal jobs. The key is read only by the host-side client. Check the 2077 usage console for actual billed cost.

For a network or Docker interruption, inspect the traces, trial errors and endpoint usage. Restore the same settings, then use `bash pair.sh STAGE N --resume` (substitute the stage and run number). Existing validated responses for that side and run can be replayed when the subsequent file transfer or verifier failed. An HTTP timeout may still have reached the provider. Keep any malformed/truncated response and diagnose it. Deleting a low score or resampling a completed invalid model response biases the result. If a model/prompt/configuration correction is needed, preserve the prior workspace and start paired sanity again with a fresh experimental run directory. Both sides use the same response parser.

### What each half executes

For example, these are the two underlying runners and the combined check for trial 1. Use `pair.sh` for the normal workflow.

```bash
python original.py full 1
python harbor_run.py full 1
python report.py check full 1
```

Original evaluation is upstream’s `evaluate_v1.0.py` applied independently to Ans and Full. To reproduce original trial 1 after it finishes, from the work directory (adjust the first line for your upstream directory):

```bash
UPSTREAM="${MUSIQUE_UPSTREAM:-../MuSiQue}"
for v in ans full; do
  python -B "$UPSTREAM/evaluate_v1.0.py" \
    "runs/full/original-1/${v}_predictions.jsonl" \
    "runs/full/original-1/${v}_gold.jsonl"
done
```

Harbor loads the real generated task, sends its instruction to the shared client and writes the response as `/workspace/prediction.json`. Its separate verifier exports the prediction and reward. The runner executes `python -m musique.audit` against the finished job. The official variant scores are in `runs/full/harbor-1-audit/audit.json` under `official_metrics`. They can be reproduced with the following command, without making model calls.

```bash
python -B -m musique.audit --tasks tasks/full --job runs/full/harbor-1 \
  --output replay/harbor-1-audit
```

## 5. Interpret, record, and stage the evidence

There are three Ans metrics (answer EM, answer F1, support F1) and five Full metrics (those three plus grouped answer sufficiency F1 and grouped support sufficiency F1). In Full, ordinary answer/support metrics use the answerable record for each ID; grouped scores use both independent responses. Harbor’s live per-record diagnostics pool different denominators. Use its audited official variant scores for the parity table.

For each metric on each side, retain three official run scores on the 0–1 scale. Report the mean and sample SEM = sample standard deviation divided by √3. The ranges match when max(original) ≥ min(Harbor) and max(Harbor) ≥ min(original), including equality. Apply this to each of the eight metrics. MSE is additional evidence requested by the PR. For each of the 24 question IDs, average that metric over the three runs on each side, square the difference between the two averages, then average the 24 squared differences. Both Full sufficiency values use a complete pair for each ID.

| Output                                           | What to use                                                  |
| ------------------------------------------------ | ------------------------------------------------------------ |
| `report/README.md`                               | Parity table with mean ± SEM, per-question MSE and overlap for each metric |
| `report/parity_experiment.json`                  | Local Step 6 draft with three raw scores per side; published links are pending until supplied |
| `report/comparison.json`                         | Metric-level comparison with MSE and overlap flags           |
| `report/hf/adapters/musique/results_collection/` | Six trial summaries, including per-question scores           |
| `runs/`                                          | Raw original predictions and responses, Harbor job configs, traces, verifier outputs and audits |

If a range fails, preserve the measurements. Inspect errors and timeouts, compare the task-level traces, then check which contexts consistently differ on one side, including Full pair identity and prompt differences. Follow the Step 5 diagnostic sequence. A small MSE or overlapping SEM bars cannot substitute for overlapping raw ranges.
