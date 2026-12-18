"""Verify paired MuSiQue jobs and produce a local parity report."""

import argparse
from collections import defaultdict
from datetime import datetime
import filecmp
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from statistics import mean, stdev
import sys

sys.dont_write_bytecode = True

STAGES = {"smoke9": 3, "smoke3": 1, "full": 24}  # unique question IDs
VARIANTS = ("ans", "full")
SIDES = ("original", "harbor")
AGENT = "musique-one-call@1.0.0"
ADAPTER_PR = "https://github.com/harbor-framework/adapters/pull/79"
DATASET_PR = "https://github.com/harbor-framework/harbor-datasets/pull/376"
ORIGINAL_RUNNER = "https://github.com/YK-YoungK/adapters/tree/0b8e0185bbf1bd50f1782c4dd3467e688b889278/src/musique/parity"
UPSTREAM = "https://github.com/StonyBrookNLP/MuSiQue"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_harbor_config(source, output, model):
    """Make the kit's first formal Harbor job portable without changing the saved input."""
    import yaml

    job = read_json(source)
    agent, = job["agents"]
    dataset, = job["datasets"]
    metric, = job["metrics"]
    if (job["schema_version"] != 2 or job["job_name"] != "harbor-1"
            or agent["import_path"] != "harbor_agent:MuSiQueOneCall"
            or agent["model_name"] != model or metric["type"] != "uv-script"):
        raise ValueError(f"Expected the first formal MuSiQue Harbor job for {model} in {source}")
    dataset["path"] = "tasks/full"
    metric["kwargs"]["script_path"] = "../src/musique/trial_metrics.py"
    job["jobs_dir"] = "replay/full"
    agent["kwargs"]["trace_dir"] = "replay/full/harbor-1-traces"
    output.write_text(
        "# Run from src/musique/parity after setup, task preparation and client lock.\n"
        + yaml.safe_dump(job, sort_keys=False), encoding="utf-8")


def jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def get_reference(stage):
    reference = {}
    manifest = read_json(Path("manifest.json"))
    expected_ids = set(manifest["stages"][stage])
    for variant in VARIANTS:
        path = Path("subsets") / stage / f"{variant}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["subset_sha256"][stage][variant]:
            raise ValueError(f"Frozen subset checksum differs: {path}")
        rows = jsonl(path)
        records = {(r["id"], r["answerable"]): r for r in rows}
        ids = {r["id"] for r in rows}
        labels = [True] if variant == "ans" else [False, True]
        expected_keys = {(qid, label) for qid in ids for label in labels}
        if len(ids) != STAGES[stage] or len(rows) != len(records) or records.keys() != expected_keys:
            raise ValueError(f"Incomplete or duplicate {variant} examples in frozen {stage} subset")
        if expected_ids != ids:
            raise ValueError(f"Frozen IDs differ from {path}")
        reference[variant] = records
    return reference


def question_scores(variant, rows):
    # Keep upstream's per-question precision. The evaluator rounds only the final dataset scores.
    from metrics.answer import AnswerMetric
    from metrics.support import SupportMetric
    from metrics.group_answer_sufficiency import GroupAnswerSufficiencyMetric
    from metrics.group_support_sufficiency import GroupSupportSufficiencyMetric

    answer, support = AnswerMetric(), SupportMetric()
    group_answer, group_support = GroupAnswerSufficiencyMetric(), GroupSupportSufficiencyMetric()
    for gold, pred in rows:
        answers = [gold["answer"], *gold["answer_aliases"]]
        indices = [p["idx"] for p in gold["paragraphs"] if p["is_supporting"]]
        if gold["answerable"]:
            answer(pred["predicted_answer"], answers)
            support(pred["predicted_support_idxs"], indices)
        if variant == "full":
            suff = (pred["predicted_answerable"], gold["answerable"], gold["id"])
            group_answer(pred["predicted_answer"], answers, *suff)
            group_support(pred["predicted_support_idxs"], indices, *suff)
    em, f1 = answer.get_metric()
    result = {"answer_f1": f1, "answer_em": em, "support_f1": support.get_metric()[1]}
    if variant == "full":
        result["group_answer_sufficiency_f1"] = group_answer.get_metric()["f1"]
        result["group_support_sufficiency_f1"] = group_support.get_metric()["f1"]
    return result


def verified_scores(variant, folder, reference, official, from_traces):
    from prepare import task_slug
    gold = jsonl(folder / f"{variant}_gold.jsonl")
    preds = jsonl(folder / f"{variant}_predictions.jsonl")
    if len(gold) != len(preds) or len(gold) != len(reference):
        raise ValueError(f"Wrong prediction/gold count in {folder}/{variant}")
    by_id = defaultdict(list)
    seen = set()
    for row, pred in zip(gold, preds, strict=True):
        key = (row["id"], row["answerable"])
        if key in seen or reference.get(key) != row or pred["id"] != row["id"]:
            raise ValueError(f"Duplicated, changed or misaligned record {key!r} in {folder}/{variant}")
        if pred != from_traces[task_slug(row, variant)]:
            raise ValueError(f"Scored output differs from the saved response for {key} in {folder}")
        seen.add(key)
        by_id[row["id"]].append((row, pred))
    per_id = {qid: question_scores(variant, rows) for qid, rows in sorted(by_id.items())}
    metrics = next(iter(per_id.values())).keys()
    if metrics != official.keys():
        raise ValueError(f"Wrong official metrics in {folder}/{variant}: {list(official)}")
    for metric in metrics:
        score = official[metric]
        calculated = mean(values[metric] for values in per_id.values())
        # Official JSON uses three decimal places, including tie-to-even behavior.
        if not (math.isfinite(score) and 0 <= score <= 1 and abs(score - calculated) <= 0.000500000001):
            raise ValueError(f"Per-question scores disagree with {folder}/{variant} {metric}")
    return per_id


def returned_model(cfg):
    recorded = read_json(Path("returned-model.json"))
    model = recorded["model"]
    # Only the original, alias-locked experiment lacks a requested_model field.
    # Its individual responses are still checked against the observed snapshot.
    legacy = ("requested_model" not in recorded
              and cfg["snapshot"] == cfg["model"] == "deepseek-v4.1-flash"
              and model == "deepseek-v4-1-flash-261017")
    if not model or (not legacy and (
            recorded.get("requested_model") != cfg["model"] or model != cfg["snapshot"])):
        raise ValueError("Recorded model differs from the locked route or snapshot")
    return model


def check_protocol(stage, number, base):
    from client import parse_response
    manifest_file = Path("manifest.json")
    manifest = read_json(manifest_file)
    locked = read_json(Path("protocol.json"))
    cfg = locked["client"]
    if cfg["agent"] != AGENT:
        raise ValueError("The recorded client version differs from the reporting protocol")
    original = base / f"original-{number}"
    settings = read_json(original / "run_config.json")
    expected = {"side": "original", "stage": stage, "run": number, "client": cfg,
                "sample_manifest_sha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest()}
    if settings != expected or read_json(base / f"harbor-{number}-protocol.json") != locked:
        raise ValueError(f"Run and frozen protocols differ for {stage} pair {number}")
    model = returned_model(cfg)
    ids = set(manifest["stages"][stage])
    outputs = {side: {} for side in SIDES}
    for slug, record in manifest["records"].items():
        if record["id"] not in ids:
            continue
        h = record["prompt_sha256"]
        a = read_json(original / "traces" / f"{slug}.json")
        b = read_json(base / f"harbor-{number}-traces" / f"{h}.json")
        if a["request"] != b["request"]:
            raise ValueError(f"Original and Harbor sent different requests for {slug}")
        request = a["request"]
        messages = request["messages"]
        prompt = messages[-1]["content"]
        if (hashlib.sha256(prompt.encode()).hexdigest() != h or request["model"] != cfg["model"]
                or messages != [{"role": "system", "content": cfg["system"]}, {"role": "user", "content": prompt}]
                or {k: v for k, v in request.items() if k not in {"messages", "model"}} != cfg["parameters"]):
            raise ValueError(f"Request for {slug} differs from the frozen prompt or settings")
        for side, trace in zip(SIDES, [a, b], strict=True):
            if trace["protocol"] != cfg or trace["response"]["model"] != model:
                raise ValueError(f"Saved response uses a different model or protocol for {slug}")
            outputs[side][slug] = parse_response(trace["response"], record["id"])
    return outputs


def load_pair(stage, number, reference):
    base = Path("runs") / stage
    from_traces = check_protocol(stage, number, base)
    audit_dir = base / f"harbor-{number}-audit"
    audit = read_json(audit_dir / "audit.json")
    count = 3 * STAGES[stage]
    if (audit["status"] != "passed" or audit["split"] != "dev" or audit["expected_tasks"] != count
            or audit["audited_trials"] != count or audit["require_perfect"]):
        raise ValueError(f"Expected a complete {count}-task model audit in {audit_dir}")
    result = {}
    for side in SIDES:
        folder = audit_dir if side == "harbor" else base / f"original-{number}"
        scores = audit["official_metrics"] if side == "harbor" else {
            v: read_json(folder / f"{v}_metrics.json") for v in VARIANTS
        }
        per_id = {v: verified_scores(v, folder, reference[v], scores[v], from_traces[side]) for v in VARIANTS}
        result[side] = {"side": side, "trial": number, "tasks": count,
                        "official_metrics": scores, "per_question": per_id}
    return result, audit["job_finished_at"]


def mean_sem(scores):
    return f"{mean(scores):.6f} ± {stdev(scores)/math.sqrt(len(scores)):.6f}"


def load_runs(n):
    if n < 3:
        raise ValueError("The PR proposal specifies three complete runs per side.")
    for smoke in ("smoke9", "smoke3"):
        load_pair(smoke, 1, get_reference(smoke))
    ref = get_reference("full")
    return zip(*(load_pair("full", number, ref) for number in range(1, n + 1)))


def verified_metrics(pairs):
    rows = []
    for variant in VARIANTS:
        for metric in pairs[0]["original"]["official_metrics"][variant]:
            runs = {s: [p[s]["official_metrics"][variant][metric] for p in pairs] for s in SIDES}
            original, harbor = runs.values()
            ids = pairs[0]["original"]["per_question"][variant]
            differences = []
            for qid in ids:
                a, b = (mean(p[s]["per_question"][variant][qid][metric] for p in pairs) for s in SIDES)
                differences.append((a - b) ** 2)
            rows.append({"benchmark_name": f"MuSiQue-{variant.title()} v1.0 dev", "metric": metric,
                         "original": mean_sem(original), "harbor": mean_sem(harbor),
                         "original_runs": original, "harbor_runs": harbor,
                         "per_question_mse": mean(differences),
                         "ranges_overlap": max(original) >= min(harbor) and max(harbor) >= min(original)})
    failures = [r["benchmark_name"] + " " + r["metric"] for r in rows if not r["ranges_overlap"]]
    if failures:
        raise ValueError("Investigate non-overlapping run ranges: " + ", ".join(failures))
    return rows


def parity_metrics(rows):
    return [{k: v for k, v in row.items() if k not in {"per_question_mse", "ranges_overlap"}} for row in rows]


def report_entry(pairs, finished, protocol, metrics):
    settings = protocol["client"]
    runtime = protocol["runtime"]
    model = returned_model(settings)
    links = {
        "original_parity_repo": os.getenv("PARITY_ORIGINAL_FORK", ORIGINAL_RUNNER).strip(),
        "dataset_pr": os.getenv("PARITY_DATASET_PR", DATASET_PR).strip(),
        "parity_pr": os.getenv("PARITY_HF_PR", "").strip(),
    }
    notes = ("MuSiQue v1.0 dev only. The adapter supports 67,065 labeled train/dev records. "
             "The dev population for this experiment is 7,251 records. The sample has eight IDs "
             "per hop count (2, 3 and 4), one Ans record and two independent Full records per ID. "
             "Both prompts expose hop count and decomposition IDs in the question ID. "
             "Run scores use the official evaluator's 0–1 scale. MSE uses unrounded per-question "
             "scores averaged first across runs. Exact protocol and revisions accompany the evidence.")
    notes += (f" Harbor {runtime['harbor_version']} at {runtime['harbor_sha']}. "
              f"Both sides used the same host-side {AGENT} client, gateway and one-turn system/user prompt "
              f"with {json.dumps(settings['parameters'])}, zero tools and {settings['request_timeout_seconds']}s request timeout. "
              f"Both requested {settings['model']} and the gateway returned {model}. "
              "Model evidence covers both sides of the 9-task check and 3-task "
              "extension and the 72-task paired runs. See protocol.json and manifest.json for the immutable "
              "runtime revisions, install and inference settings, and per-record prompt digests.")
    entry = {"adapter_name": "musique", "agent": AGENT, "model": model, "date": max(finished)[:10],
             "adapted_benchmark_size": 7251, "parity_benchmark_size": 72, "number_of_runs": len(pairs),
             "notes": notes, "original_parity_repo": links["original_parity_repo"], "adapter_pr": [ADAPTER_PR],
             "dataset_pr": [links["dataset_pr"]] if links["dataset_pr"] else [],
             "parity_pr": [links["parity_pr"]] if links["parity_pr"] else [],
             "metrics": parity_metrics(metrics)}
    return entry, links


def write_report(pairs, finished, protocol):
    metrics = verified_metrics(pairs)
    entry, links = report_entry(pairs, finished, protocol, metrics)
    base = Path("report")
    n, model, notes = len(pairs), entry["model"], entry["notes"]
    for trial, pair in enumerate(pairs, 1):
        for side, result in pair.items():
            write_json(base / "hf/adapters/musique/results_collection" / f"result_{side}_trial{trial}.json",
                       {"model": model, "agent": AGENT, **result})
    write_json(base / "parity_experiment.json", [entry])
    write_json(base / "comparison.json", metrics)
    table = ["## Comparison with Original Benchmark (Parity)", "", notes, "",
             "| Agent | Model | Metric | Runs | Dataset Size | Original (mean ± SEM) | Harbor (mean ± SEM) |",
             "|---|---|---|---:|---|---:|---:|"]
    for row in metrics:
        variant = "Ans" if "-Ans" in row["benchmark_name"] else "Full"
        count = "24/2,417" if variant == "Ans" else "48/4,834"
        table.append(f"| {AGENT} | {model} | {variant} {row['metric']} | {n} | {count} (0.99%) | "
                     f"{row['original']} | {row['harbor']} |")
    table += ["", "Full includes 48 records. Answer and support scores use the 24 answerable records, "
              "and sufficiency scores use all 24 pairs. See [comparison.json](comparison.json) for "
              "per-question MSE and run-range overlap.",
              "", f"[Original benchmark]({UPSTREAM}) · [Adapter PR]({ADAPTER_PR})"]
    for name, url in links.items():
        table.append(f"- [{name}]({url})" if url else f"- {name} — pending")
    table += ["", "Reproduce from the parity work directory using the companion runbook and frozen manifest.",
              "", "```bash", "python prepare.py",
              "for stage in smoke9 smoke3; do", '  python original.py "$stage" 1',
              '  python harbor_run.py "$stage" 1', '  python report.py check "$stage" 1', "done",
              "for run in 1 2 3; do", '  python original.py full "$run"', '  python harbor_run.py full "$run"',
              '  python report.py check full "$run"', "done", "python report.py finish", "```", ""]
    (base / "README.md").write_text("\n".join(table), encoding="utf-8")
    print(f"All {len(metrics)} metrics overlap across {n} paired runs. Saved in {base}/.")
    if not all(links.values()):
        print("Submission links are pending. Fill the real fork and PR URLs when available.")
    return 0


def copy_evidence(source, dest):
    # Never package links to unrelated host files, including nested ones.
    exclude = shutil.ignore_patterns("__pycache__", "*.pyc", ".lock", ".venv", ".DS_Store")

    def check_link(path):
        if path.is_symlink():
            raise ValueError(f"Symlink in evidence: {path}")

    def ignore(folder, names):
        skipped = exclude(folder, names)
        folder = Path(folder)
        for name in set(names) - skipped:
            check_link(folder / name)
        return skipped

    for path in (*source.parents, source):
        check_link(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, dest, symlinks=True, ignore=ignore)
    else:
        shutil.copy2(source, dest, follow_symlinks=False)


def oracle_summary(job_dir, audit_dir, count):
    audit = read_json(audit_dir / "audit.json")
    job = read_json(job_dir / "result.json")
    scores = audit["official_metrics"]
    if (audit["expected_tasks"] != count or audit["audited_trials"] != count
            or audit["require_perfect"] is not True or audit["status"] != "passed"
            or audit["split"] != "dev" or {a["name"] for a in audit["agents"]} != {"oracle"}
            or len(scores["ans"]) != 3 or len(scores["full"]) != 5
            or any(value != 1 for v in VARIANTS for value in scores[v].values())
            or not job["finished_at"] or audit["job_finished_at"] != job["finished_at"]
            or job.get("exception_info") or len(list(job_dir.glob("*/result.json"))) != count):
        raise ValueError(f"Expected a complete, audited {count}-task dev oracle in {job_dir}")
    return audit


def replay_job(job_dir, audit_dir, saved, tasks_dir, *, require_perfect):
    """Replay the actual job and compare its exports without rewriting the saved audit."""
    from musique.audit import audit_job

    # The original job and tasks may have moved. Validate provenance without
    # requiring the uploader to reproduce the experiment machine's paths.
    if (datetime.fromisoformat(saved["audited_at"]).tzinfo is None
            or not all(Path(saved[k]).is_absolute() for k in ("tasks_dir", "job_dir"))):
        raise ValueError(f"Invalid audit provenance in {audit_dir}")
    if tasks_dir is None:
        tasks_dir = Path(saved["tasks_dir"])
    if not tasks_dir.is_dir():
        raise ValueError(f"Missing tasks at {tasks_dir}. Supply the matching generated tasks.")
    with tempfile.TemporaryDirectory() as tmp:
        replay_dir = Path(tmp)
        replay = audit_job(tasks_dir, job_dir, replay_dir, require_perfect=require_perfect,
                           require_verifier_logs=True)
        for field in ("status", "evidence", "split", "require_perfect", "agents", "environments",
                      "job_started_at", "job_finished_at", "expected_tasks", "audited_trials",
                      "aggregate", "official_metrics"):
            if saved[field] != replay[field]:
                raise ValueError(f"Replay differs from {audit_dir}/audit.json in {field}")
        if saved["exports"].keys() != replay["exports"].keys():
            raise ValueError(f"Unexpected audit exports in {audit_dir}")
        export_root = Path(saved["exports"]["ans"]["gold"]).parent
        if not export_root.is_absolute():
            raise ValueError(f"Invalid audit export path in {audit_dir}")
        for variant in VARIANTS:
            exported = saved["exports"][variant]
            expected = replay["exports"][variant]
            if exported.keys() != expected.keys() or exported["records"] != expected["records"]:
                raise ValueError(f"Incorrect {variant} export metadata in {audit_dir}")
            for kind in ("gold", "predictions", "official_metrics"):
                name = Path(expected[kind]).name
                if Path(exported[kind]) != export_root / name:
                    raise ValueError(f"Incorrect audit export path for {name} in {audit_dir}")
                if not filecmp.cmp(audit_dir / name, replay_dir / name, shallow=False):
                    raise ValueError(f"Replay differs from saved export: {audit_dir / name}")


def verify_oracle(job_dir, audit_dir, count, tasks_dir=None):
    saved = oracle_summary(job_dir, audit_dir, count)
    replay_job(job_dir, audit_dir, saved, tasks_dir, require_perfect=True)


def copy_oracle(job, audit, dest_job, dest_audit, count, tasks=None):
    copy_evidence(job, dest_job)
    copy_evidence(audit, dest_audit)
    verify_oracle(dest_job, dest_audit, count, tasks)


def verify_model_job(folder, stage, number, model):
    job = folder / f"harbor-{number}"
    audit = folder / f"harbor-{number}-audit"
    saved = read_json(audit / "audit.json")
    agent, = saved["agents"]
    if (saved["require_perfect"] is not False
            or f"{agent['name']}@{agent['version']}" != AGENT or agent["model_info"]["name"] != model
            or saved["audited_trials"] != 3 * STAGES[stage] or saved["split"] != "dev"):
        raise ValueError(f"Unexpected model job in {job}")
    tasks = Path("tasks") / stage
    replay_job(job, audit, saved, tasks if tasks.is_dir() else None, require_perfect=False)


def stage_evidence(output, full_job, full_audit, full_tasks=None):
    # Build in a temporary sibling. A partial copy is never a finished bundle.
    if output.exists():
        raise ValueError(f"Staging destination already exists: {output}. Choose a fresh --output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    base = Path("report")
    entry, = read_json(base / "parity_experiment.json")
    full_runs = entry["number_of_runs"]
    oracles = []
    for stage, ids in STAGES.items():
        for audit in sorted((Path("runs") / stage).glob("oracle-*-audit")):
            job = audit.with_name(audit.name.removesuffix("-audit"))
            oracle_summary(job, audit, 3 * ids)
            oracles.append((stage, job, audit))
    if full_job:
        oracle_summary(full_job, full_audit, 7251)
    elif not oracles:
        raise ValueError("Missing oracle evidence. Run python harbor_run.py smoke9 1 --oracle "
                         "or supply --full-oracle-job and --full-oracle-audit.")

    # A prior successful finish may no longer describe the runs on disk.
    pairs, finished = load_runs(full_runs)
    metrics = verified_metrics(pairs)
    protocol = read_json(Path("protocol.json"))
    expected, _ = report_entry(pairs, finished, protocol, metrics)
    if entry != expected or read_json(base / "comparison.json") != metrics:
        raise ValueError("Report differs from verified runs. Run python report.py finish again.")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        tree = Path(temporary) / "evidence"
        dest = tree / "adapters/musique"
        dest.mkdir(parents=True)
        for f in ["README.md", "parity_experiment.json", "comparison.json"]:
            copy_evidence(base / f, dest / f)
        for trial, pair in enumerate(pairs, 1):
            for side, result in pair.items():
                path = Path("results_collection") / f"result_{side}_trial{trial}.json"
                source = base / "hf/adapters/musique" / path
                if read_json(source) != {"model": entry["model"], "agent": AGENT, **result}:
                    raise ValueError(f"Stale trial summary: {source}. Run python report.py finish again.")
                copy_evidence(source, dest / path)
        for f in ["manifest.json", "protocol.json", "returned-model.json"]:
            copy_evidence(Path(f), dest / f)
        write_harbor_config(Path("runs/full/harbor-1-config.json"), dest / "config.yaml",
                            read_json(dest / "protocol.json")["client"]["model"])
        copy_evidence(Path("subsets"), dest / "subsets")
        for stage, trials in (("smoke9", [1]), ("smoke3", [1]), ("full", range(1, full_runs + 1))):
            runs = Path("runs") / stage
            for n in trials:
                copy_evidence(runs / f"original-{n}", dest / f"original_parity/{stage}/original-{n}")
                for tail in ("", "-audit", "-traces", "-config.json", "-protocol.json"):
                    item = f"harbor-{n}{tail}"
                    copy_evidence(runs / item, dest / "harbor_parity" / stage / item)
                verify_model_job(dest / "harbor_parity" / stage, stage, n, protocol["client"]["model"])
                for recovery in sorted(runs.glob(f"harbor-{n}-recovery-*")):
                    copy_evidence(recovery, dest / "harbor_parity" / stage / recovery.name)
        oracle = dest / "oracle"
        oracle.mkdir()
        for stage, job, audit in oracles:
            tasks = Path("tasks") / stage
            config = job.with_name(job.name + "-config.json")
            copy_evidence(config, oracle / stage / config.name)
            copy_oracle(job, audit, oracle / stage / job.name, oracle / stage / audit.name,
                        3 * STAGES[stage], tasks if tasks.is_dir() else None)
        if full_job:
            copy_oracle(full_job, full_audit, oracle / "all-dev/job", oracle / "all-dev/audit",
                        7251, full_tasks)
        status = ("Includes the audited all-dev oracle evidence for 7,251 records." if full_job else
                  "Includes audited subset oracle runs only. The all-dev job and audit are absent.")
        with (dest / "README.md").open("a", encoding="utf-8") as out:
            out.write("\n## Evidence\n\n" + status + "\n")
            out.write("\n## Harbor job\n\n"
                      "The portable `config.yaml` uses the first formal job with four local paths changed. "
                      "The original job inputs are in `harbor_parity/full/`. "
                      "Follow sections 1–3 of the adapter's `src/musique/parity/README.md` in a fresh checkout. "
                      "Copy this bundle's `config.yaml` into `src/musique/parity/`. "
                      "From that parity directory, with the environment active, use "
                      "`PYTHONPATH=\"$PWD:$PWD/../src\" UV_NO_PROJECT=1 harbor run -c config.yaml` "
                      "for one new 72-task Harbor run. This uses API credits. "
                      "Use a fresh checkout or change both the job and trace directories for each independent repeat. "
                      "Otherwise the agent can reuse cached responses. The client and runtime record is in `protocol.json`.\n")
        tree.rename(output)
    print(f"Local evidence copied to {output}/adapters/musique. {status}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check", help="Validate one paired run and display its scores")
    check.add_argument("stage", choices=STAGES)
    check.add_argument("number", type=int)
    finish = actions.add_parser("finish", help="Build drafts and check overlap across full-sample runs")
    finish.add_argument("--runs", type=int, default=3)
    stage = actions.add_parser("stage", help="Copy local HF evidence into a fresh directory, without uploading")
    stage.add_argument("--output", type=Path, default=Path("report/evidence"),
                       help="Fresh destination root for adapters/musique (default report/evidence)")
    stage.add_argument("--full-oracle-job", type=Path)
    stage.add_argument("--full-oracle-audit", type=Path)
    stage.add_argument("--full-oracle-tasks", type=Path, help="Override the task directory recorded by the audit")
    verify = actions.add_parser("verify-oracle", help="Replay an existing oracle bundle without inference")
    verify.add_argument("--job", type=Path, required=True)
    verify.add_argument("--audit", type=Path, required=True)
    verify.add_argument("--tasks", type=Path, help="Override the task directory recorded by the audit")
    verify.add_argument("--count", type=int, choices=(3, 9, 72, 7251), default=7251)
    args = parser.parse_args()
    if args.action == "verify-oracle":
        verify_oracle(args.job, args.audit, args.count, args.tasks)
        print(f"Verified {args.count} oracle trials and all six audit exports.")
        return 0
    from prepare import upstream_root
    sys.path.insert(0, str(upstream_root()))
    if args.action == "stage":
        if bool(args.full_oracle_job) != bool(args.full_oracle_audit):
            parser.error("Supply both --full-oracle-job and --full-oracle-audit together")
        if args.full_oracle_tasks and not args.full_oracle_job:
            parser.error("--full-oracle-tasks requires a full oracle job and audit")
        return stage_evidence(args.output, args.full_oracle_job, args.full_oracle_audit, args.full_oracle_tasks)
    if args.action == "check":
        pair, _ = load_pair(args.stage, args.number, get_reference(args.stage))
        print(f"Verified {3 * STAGES[args.stage]} records on each side. Official scores (0–1):")
        print(json.dumps({s: pair[s]["official_metrics"] for s in SIDES}, indent=2))
        return 0
    protocol = read_json(Path("protocol.json"))
    model = protocol["client"]["model"]
    if os.getenv("PARITY_MODEL", model) != model:
        parser.error("PARITY_MODEL differs from the frozen protocol")
    pairs, finished = load_runs(args.runs)
    return write_report(pairs, finished, protocol)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Parity report failed: {error}")
