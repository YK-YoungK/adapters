"""Verify paired MuSiQue jobs and produce a local parity report."""

import argparse
from collections import defaultdict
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
UPSTREAM = "https://github.com/StonyBrookNLP/MuSiQue"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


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
    model = read_json(Path("returned-model.json"))["model"]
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


def summarize(pairs):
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
    return rows


def write_report(pairs, finished, protocol):
    settings = protocol["client"]
    model, snapshot = settings["model"], settings.get("snapshot")
    metrics = summarize(pairs)
    base = Path("report")
    n = len(pairs)
    for trial, pair in enumerate(pairs, 1):
        for side, result in pair.items():
            write_json(base / "hf/adapters/musique/results_collection" / f"result_{side}_trial{trial}.json",
                       {"model": model, "agent": AGENT, **result})
    links = {name: os.getenv(env, "").strip() for name, env in (
        ("original_parity_repo", "PARITY_ORIGINAL_FORK"), ("dataset_pr", "PARITY_DATASET_PR"),
        ("parity_pr", "PARITY_HF_PR"))}
    notes = ("MuSiQue v1.0 dev only. The adapter supports 67,065 labeled train/dev records; "
             "the dev population for this experiment is 7,251 records. The sample has eight IDs "
             "per hop count (2, 3 and 4), one Ans record and two independent Full records per ID. "
             "Run scores use the official evaluator's 0–1 scale; MSE uses unrounded per-question "
             "scores averaged first across runs. Exact protocol and revisions accompany the evidence.")
    if snapshot:
        notes += f" Provider snapshot or deployment mapping: {snapshot}."
    else:
        notes += " The provider snapshot mapping is pending confirmation."
    returned_model = read_json(Path("returned-model.json"))["model"]
    notes += (f" Both sides used the same host-side {AGENT} client, gateway and one-turn system/user prompt "
              f"with {settings['parameters']}, zero tools and {settings['request_timeout_seconds']}s request timeout. "
              f"The gateway returned {returned_model}. Model evidence covers both sides of the 9-task check and 3-task "
              "extension and the 72-task paired runs. See protocol.json and manifest.json for the immutable "
              "runtime revisions, install and inference settings, and per-record prompt digests.")
    entry = {"adapter_name": "musique", "agent": AGENT, "model": model, "date": max(finished)[:10],
             "adapted_benchmark_size": 7251, "parity_benchmark_size": 72, "number_of_runs": n,
             "notes": notes, "original_parity_repo": links["original_parity_repo"], "adapter_pr": [ADAPTER_PR],
             "dataset_pr": [links["dataset_pr"]] if links["dataset_pr"] else [],
             "parity_pr": [links["parity_pr"]] if links["parity_pr"] else [],
             "metrics": [{k: v for k, v in m.items() if k not in {"per_question_mse", "ranges_overlap"}}
                         for m in metrics]}
    write_json(base / "parity_experiment.json", [entry])
    write_json(base / "comparison.json", metrics)
    table = ["## Comparison with Original Benchmark (Parity)", "", notes, "",
             "| Agent | Model | Metric | Runs | Dataset Size | Original (mean ± SEM) | Harbor (mean ± SEM) | Per-question MSE | Ranges overlap |",
             "|---|---|---|---:|---|---:|---:|---:|---|"]
    for row in metrics:
        variant = "Ans" if "-Ans" in row["benchmark_name"] else "Full"
        count = "24/2,417" if variant == "Ans" else "48/4,834"
        table.append(f"| {AGENT} | {model} | {variant} {row['metric']} | {n} | {count} (0.99%) | "
                     f"{row['original']} | {row['harbor']} | {row['per_question_mse']:.8f} | "
                     f"{'yes' if row['ranges_overlap'] else 'no'} |")
    table += ["", f"[Original benchmark]({UPSTREAM}) · [Adapter PR]({ADAPTER_PR})"]
    for name, url in links.items():
        table.append(f"- [{name}]({url})" if url else f"- {name} — pending")
    table += ["", "Reproduce from the parity work directory using the companion runbook and frozen manifest.",
              "", "```bash", "python prepare.py",
              "for stage in smoke9 smoke3; do", '  python original.py "$stage" 1',
              '  python harbor_run.py "$stage" 1', '  python report.py check "$stage" 1', "done",
              "for run in 1 2 3; do", '  python original.py full "$run"', '  python harbor_run.py full "$run"',
              '  python report.py check full "$run"', "done", "python report.py finish", "```", ""]
    (base / "README.md").write_text("\n".join(table), encoding="utf-8")
    failures = [r['benchmark_name'] + ' ' + r['metric'] for r in metrics if not r['ranges_overlap']]
    if failures:
        print("Investigate non-overlapping run ranges: " + ", ".join(failures), file=sys.stderr)
    print(f"Eight metrics from {n} paired runs saved in {base}/. "
          f"Range overlap: {len(metrics) - len(failures)}/{len(metrics)}.")
    if not all(links.values()):
        print("Submission links are pending. Fill the real fork and PR URLs when available.")
    return int(bool(failures))


def copy_evidence(source, dest):
    if source.is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".lock"))
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)


def stage_evidence(output, full_job, full_audit):
    # Build in a temporary sibling. A partial copy is never a finished bundle.
    if output.exists():
        raise ValueError(f"Staging destination already exists: {output}. Choose a fresh --output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    base = Path("report")
    entry, = read_json(base / "parity_experiment.json")
    full_runs = entry["number_of_runs"]
    if full_job:
        full_job, full_audit = full_job.resolve(), full_audit.resolve()
        audit = read_json(full_audit / "audit.json")
        job = read_json(full_job / "result.json")
        if (audit["expected_tasks"] != 7251 or audit["audited_trials"] != 7251 or not audit["require_perfect"]
                or audit["status"] != "passed" or audit["split"] != "dev" or not job["finished_at"]
                or audit["job_finished_at"] != job["finished_at"]):
            raise ValueError("The selected full oracle job and audit do not establish 7,251 passing dev trials.")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        tree = Path(temporary) / "evidence"
        dest = tree / "adapters/musique"
        dest.mkdir(parents=True)
        for f in ["README.md", "parity_experiment.json", "comparison.json"]:
            copy_evidence(base / f, dest / f)
        copy_evidence(base / "hf/adapters/musique/results_collection", dest / "results_collection")
        for f in ["manifest.json", "protocol.json", "returned-model.json"]:
            copy_evidence(Path(f), dest / f)
        # JSON is a YAML 1.2 document and can be read directly by yaml.safe_load.
        write_json(dest / "config.yaml", read_json(Path("protocol.json")))
        copy_evidence(Path("subsets"), dest / "subsets")
        for stage, trials in (("smoke9", [1]), ("smoke3", [1]), ("full", range(1, full_runs + 1))):
            runs = Path("runs") / stage
            for n in trials:
                copy_evidence(runs / f"original-{n}", dest / f"original_parity/{stage}/original-{n}")
                for tail in ("", "-audit", "-traces", "-config.json", "-protocol.json"):
                    item = f"harbor-{n}{tail}"
                    copy_evidence(runs / item, dest / "harbor_parity" / stage / item)
                for recovery in sorted(runs.glob(f"harbor-{n}-recovery-*")):
                    copy_evidence(recovery, dest / "harbor_parity" / stage / recovery.name)
        oracle = dest / "oracle"
        oracle.mkdir()
        for stage in STAGES:
            runs = Path("runs") / stage
            for result in sorted(runs.glob("oracle-*-audit")):
                summary = read_json(result / "audit.json")
                if not summary["require_perfect"] or summary["status"] != "passed":
                    raise ValueError(f"Unverified oracle in {result}")
                job_name = result.name.removesuffix("-audit")
                for item in (result.name, job_name, job_name + "-config.json"):
                    copy_evidence(runs / item, oracle / stage / item)
        if full_job:
            copy_evidence(full_job, oracle / "all-dev/job")
            copy_evidence(full_audit, oracle / "all-dev/audit")
        status = ("Includes the audited all-dev oracle evidence for 7,251 records." if full_job else
                  "All-dev oracle logs are pending. Provide the matching full job and audit to include them.")
        with (dest / "README.md").open("a", encoding="utf-8") as out:
            out.write("\n## Evidence\n\n" + status + "\n")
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
    args = parser.parse_args()
    if args.action == "stage":
        if bool(args.full_oracle_job) != bool(args.full_oracle_audit):
            parser.error("Supply both --full-oracle-job and --full-oracle-audit together")
        return stage_evidence(args.output, args.full_oracle_job, args.full_oracle_audit)
    from prepare import upstream_root
    sys.path.insert(0, str(upstream_root()))
    if args.action == "check":
        pair, _ = load_pair(args.stage, args.number, get_reference(args.stage))
        print(f"Verified {3 * STAGES[args.stage]} records on each side. Official scores (0–1):")
        print(json.dumps({s: pair[s]["official_metrics"] for s in SIDES}, indent=2))
        return 0
    if args.runs < 3:
        parser.error("The PR proposal specifies three complete runs per side.")
    protocol = read_json(Path("protocol.json"))
    model = protocol["client"]["model"]
    if os.getenv("PARITY_MODEL", model) != model:
        parser.error("PARITY_MODEL differs from the frozen protocol")
    for smoke in ("smoke9", "smoke3"):
        load_pair(smoke, 1, get_reference(smoke))
    ref = get_reference("full")
    pairs, finished = zip(*(load_pair("full", n, ref) for n in range(1, args.runs + 1)))
    return write_report(pairs, finished, protocol)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Parity report failed: {error}")
