"""Run Harbor Docker trials and audit each separate verifier's result."""
import argparse
import asyncio
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from harbor.agents.base import BaseAgent
from harbor.models.task.task import Task
from client import ROOT, check_lock, frozen, ground, sha


def read(path):
    return json.loads(path.read_bytes())


def english(instruction):
    prefix, sep, value = instruction.partition("The instruction is:\n")
    if not prefix or not sep or not value.endswith("\n"):
        raise ValueError("Unrecognized generated English task template.")
    return value[:-1]


def identity(row):
    return {key: row[key] for key in ("instruction_sha256", "image_sha256")}


class ScreenSpotAgent(BaseAgent):
    @staticmethod
    def name():
        return "screenspot-gpt4x"

    def version(self):
        return "1.0.0"

    def __init__(self, *args, trace_dir=None, identity_file=None, **kwargs):
        super().__init__(*args, **kwargs)
        # Direct Harbor jobs use the shipped manifest and their own trial logs.
        # The paired runner supplies a stage-specific index and resumable traces.
        self.trace_dir = Path(trace_dir) if trace_dir is not None else self.logs_dir
        if identity_file is None:
            rows = read(ROOT / "manifest.json")["records"]
            self.identities = {row["task_id"]: identity(row) for row in rows}
        else:
            self.identities = read(Path(identity_file))

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        if self.model_name != check_lock()["model"]:
            raise ValueError("Harbor model differs from the frozen protocol")
        task_id = Path(read(self.logs_dir.parent / "config.json")["task"]["path"]).name
        expected = self.identities[task_id]
        prompt = english(instruction)
        if sha(prompt.encode()) != expected["instruction_sha256"]:
            raise ValueError(f"Harbor runtime changed the English target for {task_id}")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            screenshot = Path(td) / "screenshot.png"
            await environment.download_file("/workspace/screenshot.png", screenshot)
            if sha(screenshot.read_bytes()) != expected["image_sha256"]:
                raise ValueError(f"Harbor runtime changed the image for {task_id}")
            result = await asyncio.to_thread(ground, prompt, screenshot, self.trace_dir / f"{task_id}.json")
        raw = result["raw_response"].encode()
        saved = self.logs_dir / "prediction.txt"
        saved.write_bytes(raw)
        await environment.upload_file(saved, "/workspace/.screenspot-prediction.tmp")
        status = await environment.exec(command="mv /workspace/.screenspot-prediction.tmp /workspace/prediction.txt")
        if status.return_code:
            raise RuntimeError(f"Prediction handoff failed for {task_id}")
        context.metadata = {"task_id": task_id, **expected, "prediction_sha256": sha(raw)}


def identities(stage, tasks):
    manifest = read(ROOT / "manifest.json")
    selected = set(manifest["stages"][stage])
    rows = {r["task_id"]: r for r in manifest["records"] if r["id"] in selected}
    if len(rows) != len(selected) or {p.parent.name for p in tasks.glob("*/task.toml")} != rows.keys():
        raise ValueError("Harbor tasks differ from manifest")
    result = {}
    for slug, row in rows.items():
        task = Task(tasks / slug)
        if (sha(english(task.instruction).encode()) != row["instruction_sha256"]
                or task.config.verifier.environment_mode != "separate"
                or read(tasks / slug / "tests" / f"expected-{slug}.json") != {k:row[k] for k in ("id","bbox","img_size")}):
            raise ValueError(f"Generated task integrity check failed: {slug}")
        result[slug] = identity(row)
    return result


def validate_trial(trial, ids, traces, oracle):
    entry = read(trial / "result.json")
    if (entry.get("exception_info") or not entry.get("finished_at") or not entry.get("reward_valid")
            or entry.get("verifier_environment_mode") != "separate"):
        raise ValueError(f"Incomplete or failed trial: {trial}")
    slug = Path(entry["config"]["task"]["path"]).name
    expected = ids[slug]
    result = read(trial / "verifier/result.json")
    judgement = result.get("correctness")
    if result.get("error") or judgement not in ("correct", "wrong", "wrong_format"):
        raise ValueError(f"Missing submission or failed verifier: {trial}")
    score = int(judgement == "correct")
    if not (score == float((trial / "verifier/reward.txt").read_text()) == result["reward"]
            == entry["verifier_result"]["rewards"]["reward"]):
        raise ValueError(f"Inconsistent rewards: {trial}")
    if oracle and (score != 1 or entry["agent_info"]["name"] != "oracle"):
        raise ValueError(f"Imperfect oracle result: {trial}")
    artifact = trial / "artifacts/workspace/prediction.txt"
    raw = artifact.read_bytes()
    if not oracle:
        response = read(traces / f"{slug}.json")["response"]
        if (raw != response["choices"][0]["message"]["content"].encode()
                or entry["agent_result"]["metadata"] != {"task_id":slug, **expected, "prediction_sha256":sha(raw)}):
            raise ValueError(f"Saved prediction or model input differs: {trial}")
    return slug, score, judgement, entry["agent_info"]


def run(a, out):
    tasks = ROOT / "tasks" / a.stage
    ids = identities(a.stage, tasks)
    index = out / "identities.json"
    frozen(index, ids)
    traces = out / "traces"
    traces.mkdir(exist_ok=True)
    agent = {"name": "oracle"}
    if not a.oracle:
        cfg = check_lock()
        frozen(out / "protocol.json", cfg)
        agent = {"import_path": "harbor_side:ScreenSpotAgent", "model_name": cfg["model"],
                 "skip_model_parsing":True, "kwargs":{"trace_dir":str(traces), "identity_file":str(index)}}
    config = {"schema_version":2, "agents":[agent], "datasets":[{"path":str(tasks)}],
              "environment":{"type":"docker","delete":True}, "n_samples":1,"n_concurrent_trials":1,
              "retry":{"max_retries":0}, "jobs_dir":str(out), "job_name":"job"}
    config_path = out / "job-config.json"
    frozen(config_path, config)
    job = out / "job"
    job_status = job / "result.json"
    done = False
    if job.is_dir():
        bad, known = [], set()
        for trial in sorted(job.glob("*")):
            if not trial.is_dir() or ("__" not in trial.name and not (trial / "config.json").is_file()):
                continue
            try:
                slug, *_ = validate_trial(trial, ids, traces, a.oracle)
            except (KeyError, OSError, ValueError, TypeError) as exc:
                bad.append(trial)
                print(f"{trial.name}: {exc}", file=sys.stderr)
            else:
                if slug in known:
                    raise ValueError(f"Duplicate completed trial: {slug}")
                known.add(slug)
        status = {}
        if job_status.exists():
            try:
                status = read(job_status)
            except (ValueError, OSError):
                bad.append(job_status)
        done = bool(status.get("finished_at") and not status.get("exception_info") and not bad and known == ids.keys())
        if not done and not a.resume:
            raise ValueError(f"Inspect failed or incomplete job at {job}; use --resume after diagnosis.")
        if not done and bad:
            recovery = Path(tempfile.mkdtemp(prefix="recovery-", dir=out))
            for path in bad:
                path.rename(recovery / path.name)
    if not done:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH","")])
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        executable = str(Path(sys.executable).parent / "harbor")
        subprocess.run([executable,"run","-c",str(config_path),"--yes"], cwd=ROOT, env=env, check=True)
    status = read(job_status)
    if not status.get("finished_at") or status.get("exception_info") or status["n_total_trials"] != len(ids):
        raise ValueError("Incomplete Harbor job or wrong number of trials")
    scores, counts, agents = {}, Counter(), []
    for path in sorted(job.glob("*/result.json")):
        slug, score, judgement, info = validate_trial(path.parent, ids, traces, a.oracle)
        if slug in scores:
            raise ValueError(f"Duplicate Harbor trial: {slug}")
        scores[slug] = score
        counts[judgement] += 1
        if info not in agents:
            agents.append(info)
    if scores.keys() != ids.keys() or len(agents) != 1:
        raise ValueError("Incomplete coverage or mixed agents in Harbor job")
    audit = {"status":"passed","stage":a.stage,"repeat":a.run,"oracle":a.oracle,
             "n_tasks":len(ids),"audited_trials":len(scores),"accuracy":sum(scores.values())/len(scores),
             "counts":dict(counts),"agent_info":agents[0],"finished_at":status["finished_at"]}
    frozen(out / "scores.json", scores)
    frozen(out / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke8","full"))
    parser.add_argument("run", type=int, choices=(1,2,3))
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    if a.stage == "smoke8" and a.run != 1:
        parser.error("Use run 1 for smoke8.")
    side = "oracle" if a.oracle else "harbor"
    out = ROOT / "runs" / a.stage / f"{side}-{a.run}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a, out)
