# Run the MuSiQue parity experiment

The maintainer approved 24 dev question IDs and requested **DeepSeek 4.1 Flash** in the final reply. Each side makes one independent chat-completions call for each Ans example and each of the two Full examples. The original runner reads official JSONL. The Harbor runner reads the generated task through Harbor, writes the model result to the container, and invokes the adapter’s separate verifier and post-run audit. The same host-side Python client and request settings serve both sides.

## 1. Set up the pinned runtime

Start at the root of the adapters checkout with Git, uv 0.13.5 or newer, Docker
and Docker Compose available. The setup works from any branch or detached HEAD.

```bash
cd src/musique/parity
git clone https://github.com/StonyBrookNLP/MuSiQue.git ../MuSiQue
git -C ../MuSiQue checkout --detach 922ac98f19a201998dbdae6d7f2887a5258dbdeb
bash setup.sh
source .venv/bin/activate
```

If MuSiQue is already on disk, skip the clone and checkout commands and set
`MUSIQUE_UPSTREAM` to its absolute path. Setup compares the evaluator and metrics
with the vendored files. Run the rest of this guide from `src/musique/parity`.

Setup installs Harbor 0.28.0 at [88861296](https://github.com/harbor-framework/harbor/tree/88861296dea0a2271f063ccf2fb219b94c2fe284).
The runner uses the version 2 job schema, which Harbor 0.27.0 cannot load.
For a new experiment on another Harbor revision, set `PARITY_HARBOR_SHA` to
its full commit SHA before the first setup in a fresh checkout. Both runners
use the packages, Docker image and revisions recorded in `runtime.json`.
`bash setup.sh --check` verifies them before each pair.

## 2. Freeze the dev subset before spending

```bash
python prepare.py
python -c 'import json; m=json.load(open("manifest.json")); print(*m["stages"]["full"], sep="\n")'
```

If you already have the two official files in a different folder, export `MUSIQUE_DATA_DIR` with that directory before running `prepare.py`. A source-code clone alone may have no downloaded dataset. Preparation can obtain the two dev JSONLs (about 90 MB) and verifies both against the branch’s SHA-256 pins. It can fall back to the official Drive archive. Names are `musique_ans_v1.0_dev.jsonl` and `musique_full_v1.0_dev.jsonl`. The source files may remain under your upstream clone.

The full dev split has 2,417 distinct IDs and 7,251 records. The kit ranks IDs within each hop count by SHA-256 using seed `musique-pr79-dev-v1`. It takes eight each for 2, 3 and 4 hops. Each selected ID yields exactly one Ans record and the two distinct Full contexts. The shipped manifest lists all 24 IDs, 72 task slugs, source row numbers, checksums and expected prompt digests. Its SHA-256 is `9791b0832ba0d26c3d7faf05e93196a666b293052611d14b0b77652d1b7914c5`. Preparation recomputes it from the source files.

| Work directory                     | Contents                                                     |
| ---------------------------------- | ------------------------------------------------------------ |
| `subsets/full/{ans,full}.jsonl`    | Original selected dev records, in upstream order (24 Ans and 48 Full) |
| `tasks/full/`                      | 72 generated Harbor task directories created with the branch’s adapter |
| `subsets/smoke9/`, `tasks/smoke9/` | Three IDs, one per hop count, with all nine contexts         |
| `subsets/smoke3/`, `tasks/smoke3/` | A fourth ID and its three contexts, disjoint from the first nine |

The recorded `full` **stage** means the whole 72-task parity sample. Both dataset **variants**, Ans and Full, are present in every stage. The balanced sample supports a conclusion about these 24 IDs; its distribution differs from that of the whole dev split.

For each record, preparation constructs the original prompt from the question and all paragraphs, retaining original indices, titles, text and order. It compares the UTF-8 bytes against the generated Harbor instruction. Full partners are answered in separate model contexts. The prompt omits support flags, answers, aliases, decomposition text, the other context and the oracle solution. Both sides retain the upstream ID, which reveals the hop count and component IDs. See [Notes & Caveats](../README.md#notes--caveats) for the support-count hint. The Ans prompt follows the branch’s instruction to set answerability true.

This Docker check uses zero model calls. Staging requires at least one audited oracle job. You can skip this check if you have the full dev oracle job and its passing audit.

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

The recorded experiment used the following route and returned snapshot. Confirm
the dated ID with the provider before locking a run. A route alias alone cannot
pin the deployment.

```bash
export PARITY_MODEL='deepseek-v4.1-flash'
export PARITY_SNAPSHOT='deepseek-v4-1-flash-261017'
python client.py lock
```

`protocol.json` locks the client, route, snapshot, system prompt and runtime.
Both sides use one turn, no tools, temperature 0, a 65,536-token output limit,
a 480-second HTTP timeout and `"thinking": {"type": "disabled"}`. Despite that
request, 2077AI returned reasoning in all 432 formal responses. The historical
protocol stored the alias in both fields. The snapshot in the parity table
comes from the actual responses. New runs check `response.model` against the
dated snapshot for both fresh and cached responses. `returned-model.json`
records both requested and returned IDs.

The same system message on each side tells the model that the caller will write
its JSON to the expected file. To resume in a new shell, activate the same
environment and re-export the key, endpoint, route and snapshot.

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
| `report/README.md`                               | Seven-column parity table with mean ± sample SEM |
| `report/parity_experiment.json`                  | Draft with three raw scores per side and submission links |
| `report/comparison.json`                         | Metric-level comparison with MSE and overlap flags           |
| `report/hf/adapters/musique/results_collection/` | Six trial summaries, including per-question scores           |
| `runs/`                                          | Raw original predictions and responses, Harbor job configs, traces, verifier outputs and audits |

If a range fails, preserve the measurements. Inspect errors and timeouts, compare the task-level traces, then check which contexts consistently differ on one side, including Full pair identity and prompt differences. Follow the Step 5 diagnostic sequence. A small MSE or overlapping SEM bars cannot substitute for overlapping raw ranges.

### Stage an upload locally

`finish` checks all run ranges before writing a report. Set `PARITY_HF_PR` to
the upstream Hugging Face discussion URL when available. `PARITY_ORIGINAL_FORK`
and `PARITY_DATASET_PR` override the linked runner and dataset PR. Rerun
`python report.py finish` to refresh the links without inference. Keep these
variables consistent between `finish` and `stage` so the metadata matches.

From the original work directory containing the smoke and full runs, use the
following command to include the audited all-dev oracle.

```bash
python report.py stage --output report/evidence \
  --full-oracle-job ../jobs/musique-dev-oracle \
  --full-oracle-audit ../jobs/musique-dev-oracle-audit
```

For a subset-only bundle, omit the full oracle flags after completing the smoke
oracle above. Staging rejects symbolic links and stale metadata. It replays
the copied Harbor model and oracle jobs, checking trial results, predictions,
rewards, diagnostics and the six exports for each job. Only the oracle must
score perfectly. No new requests or Docker jobs are needed.

Keep the generated tasks in `tasks/<stage>/` or at their recorded paths. Use
`--full-oracle-tasks PATH` if the dev tasks moved. To check an existing oracle
bundle, see `uv run --locked python report.py verify-oracle --help`.

The bundle in `report/evidence/adapters/musique/` includes both smoke stages
and the full runs for each side, the Harbor job in `config.yaml`, the shared
protocol in `protocol.json`, and the full audit under
`oracle/all-dev/audit/` when supplied. Review that directory before uploading.
Keep virtual environments, caches and local work directories out of the upload.
Staging does not publish files.
