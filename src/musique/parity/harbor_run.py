"""Run a MuSiQue subset in Harbor and audit the separate verifier's submissions."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from harbor.models.task.task import Task

sys.dont_write_bytecode = True
from prepare import ADAPTER, ROOT, digest, freeze, json_bytes


def checked_tasks(stage, tasks, manifest):
    ids = set(manifest["stages"][stage])
    rows = {slug: row for slug, row in manifest["records"].items() if row["id"] in ids}
    if {p.parent.name for p in tasks.glob("*/task.toml")} != rows.keys():
        raise ValueError(f"Task directories differ from the frozen manifest: {tasks}")
    hashes = set()
    for slug, row in rows.items():
        task = Task(tasks / slug)
        # This is the actual runtime string including terminal newline(s).
        prompt_hash = digest(task.instruction.encode("utf-8"))
        if prompt_hash != row["prompt_sha256"] or prompt_hash in hashes:
            raise ValueError(f"Changed or duplicate Harbor model input: {slug}")
        hashes.add(prompt_hash)
        if (task.config.verifier.environment_mode != "separate"
                or "/workspace/prediction.json" not in task.config.artifacts):
            raise ValueError(f"Task requires separate grading and prediction.json handoff: {slug}")
    return rows


def incomplete_trials(job):
    """Find interrupted/errored trial dirs that Harbor would remove or skip."""
    result = []
    for trial in sorted(job.iterdir()):
        if not trial.is_dir() or trial.name.startswith("."):
            continue
        if not (trial / "config.json").exists() and "__" not in trial.name:
            continue
        path = trial / "result.json"
        try:
            record = json.loads(path.read_bytes())
        except (FileNotFoundError, ValueError):
            record = {}
        if not record.get("finished_at") or record.get("exception_info"):
            result.append(trial)
    return result


def run(args):
    runs = ROOT / "runs" / args.stage
    name = ("oracle" if args.oracle else "harbor") + f"-{args.run}"
    job = runs / name
    audit = runs / f"{name}-audit"
    # A failed validation must never leave a success certificate from an older run.
    (audit / "audit.json").unlink(missing_ok=True)
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    tasks = ROOT / "tasks" / args.stage
    rows = checked_tasks(args.stage, tasks, manifest)
    settings = yaml.safe_load((ADAPTER / "run_musique.yaml").read_text())
    # Resolve against the adapter, even though the job runs from parity/.
    for metric in settings["metrics"]:
        script = (ADAPTER / metric["kwargs"]["script_path"]).resolve(strict=True)
        metric["kwargs"]["script_path"] = str(script)

    agent = {"name": "oracle"}
    if not args.oracle:
        import client
        locked = json.loads((ROOT / "protocol.json").read_bytes())
        if locked["client"] != client.protocol():
            raise ValueError("Model client settings differ from protocol.json.")
        if not os.environ.get("PARITY_API_KEY"):
            raise ValueError("Export PARITY_API_KEY in this shell before a model run.")
        agent = {
            "import_path": "harbor_agent:MuSiQueOneCall", "model_name": os.environ["PARITY_MODEL"],
            "skip_model_parsing": True, "kwargs": {"trace_dir": str(runs / f"{name}-traces")},
        }
        freeze(runs / f"{name}-protocol.json", json_bytes(locked))

    # The pinned Harbor 0.28.0 runtime uses the v2 job schema.
    config = {
        "schema_version": 2, "agents": [agent], "datasets": [{"path": str(tasks)}],
        "environment": settings["environment"], "metrics": settings["metrics"],
        "n_samples": 1, "n_concurrent_trials": 1,
        "jobs_dir": str(runs), "job_name": name,
        "retry": {"max_retries": 0},
    }
    config_path = runs / f"{name}-config.json"
    freeze(config_path, json_bytes(config))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ADAPTER / "src"), env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["UV_NO_PROJECT"] = "1"
    harbor = shutil.which("harbor", path=os.path.dirname(sys.executable)) or shutil.which("harbor")
    if not harbor:
        raise RuntimeError("Install Harbor in the active environment first.")

    finished = False
    if job.exists():
        failed = incomplete_trials(job)
        status_file = job / "result.json"
        if status_file.exists():
            try:
                finished = bool(json.loads(status_file.read_bytes()).get("finished_at"))
            except ValueError:
                if not args.resume:
                    raise ValueError(f"Unreadable job status: {status_file}. Inspect before using --resume.")
                recovery = Path(tempfile.mkdtemp(prefix=f"{name}-recovery-", dir=runs))
                status_file.rename(recovery / status_file.name)
        if not finished or failed:
            if not args.resume:
                raise ValueError(f"Inspect the interrupted/failed job at {job}. After diagnosis use --resume.")
            if failed:
                recovery = Path(tempfile.mkdtemp(prefix=f"{name}-recovery-", dir=runs))
                for trial in failed:
                    trial.rename(recovery / trial.name)
                print(f"Previous incomplete or failed trial artifacts saved to {recovery}", flush=True)
            finished = False
    if not finished:
        subprocess.run([harbor, "run", "-c", str(config_path), "--yes"], cwd=ROOT, env=env, check=True)

    # Check the actual recorded runtime mode/agent input separately from the
    # branch audit, which verifies task coverage, all rewards and complete pairs.
    for result_path in job.glob("*/result.json"):
        record = json.loads(result_path.read_bytes())
        if record.get("exception_info") or not record.get("finished_at"):
            raise ValueError(f"Failed or unfinished trial: {result_path}")
        if record.get("verifier_environment_mode") != "separate":
            raise ValueError(f"Expected a separate verifier: {result_path}")
        if not args.oracle:
            slug = record["task_name"].split("/")[-1]
            if record["agent_result"]["metadata"]["prompt_sha256"] != rows[slug]["prompt_sha256"]:
                raise ValueError(f"Harbor ran a different prompt for {slug}")
            if not (result_path.parent / "agent/trace.json").is_file():
                raise ValueError(f"Missing model trace: {result_path.parent}")

    cmd = [sys.executable, "-B", "-m", "musique.audit", "--tasks", str(tasks),
           "--job", str(job), "--output", str(audit)]
    if args.oracle:
        cmd.append("--require-perfect")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke9", "smoke3", "full"))
    parser.add_argument("run", type=int, choices=(1, 2, 3))
    parser.add_argument("--oracle", action="store_true", help="Use Harbor's oracle, with no model calls.")
    parser.add_argument("--resume", action="store_true", help="After diagnosis, resume a partial/errored job.")
    args = parser.parse_args()
    if args.stage != "full" and args.run != 1:
        parser.error("Use run 1 for smoke stages.")
    name = ("oracle" if args.oracle else "harbor") + f"-{args.run}"
    runs = ROOT / "runs" / args.stage
    runs.mkdir(parents=True, exist_ok=True)
    with (runs / f"{name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another runner is active for {name}.\n")
        run(args)


if __name__ == "__main__":
    main()
