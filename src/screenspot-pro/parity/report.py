"""Check ScreenSpot-Pro parity evidence and prepare local submission drafts."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import mean, stdev
import tempfile

STAGES = {"smoke8": 8, "full": 50}
SIDES = ("original", "harbor")
ADAPTER_PR = "https://github.com/harbor-framework/adapters/pull/94"
UPSTREAM = "https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding"
ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report"


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def dataset(stage):
    manifest = read(ROOT / "manifest.json")
    rows = manifest["records"]
    all_ids = {r["id"]: r for r in rows}
    stage_ids = manifest["stages"][stage]
    check(manifest["population"] == 1581 and len(all_ids) == len(rows) == 50,
          "Expected the frozen 50-task English sample from 1,581 records")
    check(len(set(stage_ids)) == len(stage_ids) == STAGES[stage], f"Unexpected sample size for {stage}")
    check(set(all_ids) == set(manifest["stages"]["full"]), "Full IDs differ from the manifest records")
    check(len({r["group"] for r in rows}) == 6 and {r["ui_type"] for r in rows} == {"text", "icon"},
          "The parity sample must cover all six domains and both target types")
    selected = {all_ids[i]["task_id"]: all_ids[i] for i in stage_ids}
    check(len(selected) == STAGES[stage] and all(s.startswith("en-") for s in selected),
          "Duplicated or non-English task IDs")
    return selected


def trial_results(job, *, raw_output=None, oracle=False):
    summary = read(job / "result.json")
    check(summary.get("finished_at") and not summary.get("exception_info"), f"Incomplete job: {job}")
    results = {}
    for path in job.glob("*/result.json"):
        trial = read(path)
        check(trial.get("finished_at") and not trial.get("exception_info"), f"Failed trial: {path}")
        task_path = trial.get("config", {}).get("task", {}).get("path")
        slug = Path(task_path).name if task_path else trial["task_name"].split("/")[-1]
        check(slug not in results, f"Duplicate trial for {slug} in {job}")
        if oracle:
            check(trial["agent_info"]["name"] == "oracle", f"Not an oracle trial: {path}")
        if raw_output is not None:
            artifact = path.parent / "artifacts/workspace/prediction.txt"
            check(artifact.read_bytes() == raw_output[slug].encode(), f"Scored model text differs: {artifact}")
        rewards = trial["verifier_result"]["rewards"]
        detail = read(path.parent / "verifier/result.json")
        value = detail["reward"]
        check(value in (0, 1) and rewards.get("reward") == value and
              value == float((path.parent / "verifier/reward.txt").read_text()) and
              not detail.get("error") and detail["correctness"] in {"correct", "wrong", "wrong_format"}
              and value == (detail["correctness"] == "correct"), f"Inconsistent verifier evidence: {path}")
        results[slug] = value
    return results


def compare_pair(stage, run, protocol_hash):
    records = dataset(stage)
    base = ROOT / "runs" / stage
    requests = {}
    models, dates, sides = set(), [], {}
    for side in SIDES:
        folder = base / f"{side}-{run}"
        scores = read(folder / "scores.json")
        check(scores.keys() == records.keys() and all(type(x) in (int, float) and x in (0, 1) for x in scores.values()),
              f"Expected a complete binary score mapping in {folder}")
        trace_dir = folder / "traces"
        check({p.stem for p in trace_dir.glob("*.json")} == scores.keys(), f"Trace coverage error: {trace_dir}")
        native = {}
        outputs = {}
        if side == "original":
            official = read(folder / "official.json")
            native = {row["id"]: row for row in official["details"]}
            totals = official["metrics"]["overall"]
            check(len(official["details"]) == len(native) == len(scores) and
                  native.keys() == {r["id"] for r in records.values()} and
                  totals["num_total"] == len(scores) and totals["num_correct_action"] == sum(scores.values()) and
                  math.isclose(totals["action_acc"], mean(scores.values()), abs_tol=1e-12),
                  f"Official evaluator totals differ in {folder}")

        for slug, row in records.items():
            trace = read(trace_dir / f"{slug}.json")
            h = trace["request_sha256"]
            check(re.fullmatch(r"[0-9a-f]{64}", h) and trace["protocol_sha256"] == protocol_hash and
                  trace["image_sha256"] == row["image_sha256"] and
                  trace["instruction_sha256"] == row["instruction_sha256"], f"Changed request inputs: {folder}/{slug}")
            check(requests.setdefault(slug, h) == h, f"Original and Harbor sent different requests for {slug}")
            response = trace["response"]
            model = response["model"]
            check(isinstance(model, str) and model.strip(), f"Missing returned model: {folder}/{slug}")
            models.add(model)
            choice, = response["choices"]
            raw = choice["message"]["content"]
            check(isinstance(raw, str), f"Missing model text: {folder}/{slug}")
            if side == "original":
                detail = native[row["id"]]
                check(raw == detail["raw_response"] and detail["correctness"] in {"correct", "wrong", "wrong_format"}
                      and scores[slug] == (detail["correctness"] == "correct"), f"Upstream evidence mismatch: {slug}")
            outputs[slug] = raw
            if isinstance(response.get("created"), (int, float)):
                dates.append(datetime.fromtimestamp(response["created"], tz=timezone.utc).date().isoformat())
        if side == "harbor":
            audit = read(folder / "audit.json")
            check(audit["status"] == "passed" and not audit["oracle"] and
                  audit["audited_trials"] == len(scores) and audit["stage"] == stage and audit["repeat"] == run and
                  trial_results(folder / "job", raw_output=outputs) == scores,
                  f"Harbor audit or verifier records disagree in {folder}")
        wrong_format = (sum(r["correctness"] == "wrong_format" for r in native.values()) if side == "original"
                        else audit["counts"].get("wrong_format", 0))
        sides[side] = {"trial": run, "action_acc": mean(scores.values()), "wrong_format": wrong_format, "scores": scores}
    check(len(models) == 1, f"Provider returned different model IDs in {stage} pair {run}: {sorted(models)}")
    return sides, requests, models.pop(), dates


def locked_config():
    f = ROOT / "protocol.json"
    cfg = read(f)
    check(cfg["manifest_sha256"] == hashlib.sha256((ROOT / "manifest.json").read_bytes()).hexdigest(),
          "Manifest changed after the protocol was frozen")
    return cfg, hashlib.sha256(f.read_bytes()).hexdigest()


def summarize(pairs):
    arrays = {s: [p[s]["action_acc"] for p in pairs] for s in SIDES}
    per_task = {}
    for slug in pairs[0]["original"]["scores"]:
        a, b = (mean(p[side]["scores"][slug] for p in pairs) for side in SIDES)
        per_task[slug] = {"original_success_rate": a, "harbor_success_rate": b, "squared_difference": (a-b)**2}
    a, b = (arrays[s] for s in SIDES)
    def describe(runs):
        return f"{mean(runs):.6f} ± {stdev(runs)/math.sqrt(len(runs)):.6f}"
    metric = {"benchmark_name": "ScreenSpot-Pro (English)", "metric": "action_acc",
              "original": describe(a), "harbor": describe(b), "original_runs": a, "harbor_runs": b}
    comparison = {"overlap": max(a) >= min(b) and max(b) >= min(a),
                  "original_range": [min(a), max(a)], "harbor_range": [min(b), max(b)],
                  "per_task_mse": mean(t["squared_difference"] for t in per_task.values()), "per_task": per_task}
    return metric, comparison


def finish():
    protocol, h = locked_config()
    pairs, dates = [], []
    _, controls, returned, _ = compare_pair("smoke8", 1, h)
    check(read(ROOT / "returned-model.json")["model"] == returned, "Response model differs from locked gateway identity")
    for n in (1, 2, 3):
        pair, hashes, model, timestamps = compare_pair("full", n, h)
        check(model == returned, "Provider returned a different model across runs")
        for slug, digest in hashes.items():
            check(controls.setdefault(slug, digest) == digest, f"Request differs across runs for {slug}")
        pairs.append(pair)
        dates.extend(timestamps)
    metric, comparison = summarize(pairs)
    manifest = read(ROOT / "manifest.json")
    model = protocol["model"]
    agent = protocol["agent"]
    mapped = protocol.get("snapshot") or "pending confirmed snapshot"
    notes = (f"English, positive targets, instruction style. Fixed 50-task sample (seed {manifest['seed']}); "
             f"one call per screenshot. Both sides used {agent}, {model}, snapshot {mapped}; the gateway returned {returned}. "
             "Actual request, screenshot and instruction digests match across sides and repeats. "
             "Eight-task paired check, then three paired runs. Accuracy and SEM use fractions. "
             "The protocol file records the installation, runtime, endpoint, prompt, image and generation settings.")
    links = {k: os.environ.get(env, "").strip() for k, env in (
        ("original_parity_repo", "PARITY_ORIGINAL_FORK"), ("dataset_pr", "PARITY_DATASET_PR"), ("parity_pr", "PARITY_HF_PR"))}
    if dates:
        last_date = max(dates)
    else:
        modified = max((ROOT / "runs/full" / f"{s}-{n}/scores.json").stat().st_mtime for s in SIDES for n in (1, 2, 3))
        last_date = datetime.fromtimestamp(modified, tz=timezone.utc).date().isoformat()
        notes += " Date uses the local completion files because gateway responses omitted creation timestamps."
    entry = {"adapter_name": "screenspot-pro", "agent": agent, "model": model, "date": last_date,
             "adapted_benchmark_size": 1581, "parity_benchmark_size": 50, "number_of_runs": 3, "notes": notes,
             "original_parity_repo": links["original_parity_repo"], "adapter_pr": [ADAPTER_PR],
             "dataset_pr": [links["dataset_pr"]] if links["dataset_pr"] else [],
             "parity_pr": [links["parity_pr"]] if links["parity_pr"] else [], "metrics": [metric]}
    write(REPORT / "parity_experiment.json", [entry])
    write(REPORT / "comparison.json", comparison)
    for n, pair in enumerate(pairs, 1):
        for s in SIDES:
            write(REPORT / "results_collection" / f"result_{s}_trial{n}.json", {"side": s, "agent": agent, "model": model, **pair[s]})
    table = ["## Comparison with Original Benchmark (Parity)", "", notes, "",
             "| Agent | Model | Metric | Runs | Dataset Size | Original (mean ± SEM) | Harbor (mean ± SEM) |",
             "|---|---|---|---:|---|---:|---:|",
             f"| {agent} | {model} | action_acc | 3 | 50/1,581 (3.16%) | {metric['original']} | {metric['harbor']} |", "",
             f"Per-task MSE is {comparison['per_task_mse']:.8f}. Each task contributes one squared difference between its two three-run success rates.",
             f"The original run range is {comparison['original_range']} and the Harbor range is {comparison['harbor_range']}. " +
             ("The ranges overlap." if comparison["overlap"] else "The ranges do not overlap. Investigate the per-task discrepancies before claiming parity."),
             "", f"[Upstream benchmark]({UPSTREAM}) · [Adapter PR]({ADAPTER_PR})", ""]
    table.extend(f"- [{name}]({url})" if url else f"- {name} — pending" for name, url in links.items())
    table += ["", "Reproduce in the parity work directory after configuring the pinned toolchain and gateway.", "",
              "```bash", "bash pair.sh smoke8 1", "bash pair.sh full 1", "bash pair.sh full 2", "bash pair.sh full 3",
              "python report.py finish", "```", ""]
    (REPORT / "README.md").write_text("\n".join(table), encoding="utf-8")
    print(f"Original {metric['original']}; Harbor {metric['harbor']}; MSE {comparison['per_task_mse']:.8f}; "
          f"overlap {comparison['overlap']}. Drafts are in {REPORT}.")
    return 0 if comparison["overlap"] else 1


def stage_evidence(destination, full_oracle):
    check(not destination.exists(), f"Choose a fresh --output directory. Already exists: {destination}")
    if full_oracle:
        results = trial_results(full_oracle, oracle=True)
        check(len(results) == 1581 and all(s.startswith("en-") and v == 1 for s, v in results.items()),
              "Full oracle must have 1,581 distinct English records with perfect verified rewards")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        source = Path(tmp) / "evidence"
        dest = source / "adapters/screenspot-pro"
        dest.mkdir(parents=True)
        for f in ["README.md", "parity_experiment.json", "comparison.json", "results_collection"]:
            copy(REPORT / f, dest / f)
        for f in ["manifest.json", "protocol.json", "returned-model.json"]:
            copy(ROOT / f, dest / f)
        protocol = read(ROOT / "protocol.json")
        write(dest / "config.yaml", protocol)  # JSON is valid YAML 1.2
        copy(ROOT / "subsets", dest / "subsets")
        for name, expected in protocol["kit_source_sha256"].items():
            source_file = ROOT / name
            check(source_file.parent == ROOT and hashlib.sha256(source_file.read_bytes()).hexdigest() == expected,
                  f"Experiment source changed before staging: {name}")
            copy(source_file, dest / "reproduction" / name)
        for name in ("setup.sh", "pair.sh", "report.py", "key.zsh", "README.md"):
            if name not in protocol["kit_source_sha256"]:
                copy(ROOT / name, dest / "reproduction" / name)
        for phase, runs in [("smoke8", [1]), ("full", [1, 2, 3])]:
            for n in runs:
                for s in SIDES:
                    copy(ROOT / "runs" / phase / f"{s}-{n}", dest / f"{s}_parity" / phase / f"{s}-{n}")
        oracle = dest / "oracle"
        oracle.mkdir()
        for phase in STAGES:
            local = ROOT / "runs" / phase / "oracle-1"
            if local.exists():
                expected = {slug: 1 for slug in dataset(phase)}
                check(read(local / "scores.json") == expected and trial_results(local / "job", oracle=True) == expected,
                      f"Incomplete oracle evidence: {local}")
                copy(local, oracle / phase)
        if full_oracle:
            copy(full_oracle, oracle / "all-english")
        status = ("Includes the complete 1,581-task English oracle job." if full_oracle else
                  "Full 1,581-task English oracle logs have not been included in this local bundle.")
        with (dest / "README.md").open("a", encoding="utf-8") as out:
            out.write("\n## Oracle evidence\n\n" + status + "\n")
        source.rename(destination)
    print(f"Local evidence copied to {destination}/adapters/screenspot-pro. {status}")
    return 0


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".lock"))
    else:
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pair = commands.add_parser("check", help="Verify one complete paired run")
    pair.add_argument("stage", choices=STAGES)
    pair.add_argument("run", type=int, choices=[1, 2, 3])
    commands.add_parser("finish", help="Create parity JSON, README, per-task MSE and trial summaries")
    stage = commands.add_parser("stage", help="Collect local Hugging Face submission evidence")
    stage.add_argument("--output", type=Path, default=REPORT / "evidence")
    stage.add_argument("--full-oracle-job", type=Path, help="Completed 1,581-task English Harbor oracle job directory")
    args = parser.parse_args()
    if args.command == "check":
        p, _, model, _ = compare_pair(args.stage, args.run, locked_config()[1])
        for s in SIDES:
            v = p[s]
            print(f"{s}  {sum(v['scores'].values())}/{len(v['scores'])} = {v['action_acc']:.6f}; "
                  f"wrong format {v['wrong_format']}  ({model})")
        a, b = (p[side]["scores"] for side in SIDES)
        print(f"Original-only successes: {sum(a[k] > b[k] for k in a)}. "
              f"Harbor-only successes: {sum(b[k] > a[k] for k in a)}.")
        return 0
    if args.command == "finish":
        return finish()
    return stage_evidence(args.output, args.full_oracle_job)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit(f"Report failed: {exc}") from None
