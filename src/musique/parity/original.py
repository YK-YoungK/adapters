"""Run one independent original-side MuSiQue repetition, in official file order."""
import argparse
import fcntl
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
from client import predict, protocol
from prepare import ROOT, VARIANTS, digest, file_sha256, freeze, json_bytes, render_prompt, task_slug, upstream_root


def run_stage(stage, run, target):
    upstream = upstream_root()
    manifest_file = ROOT / "manifest.json"
    manifest = json.loads(manifest_file.read_bytes())
    stages = manifest["stages"]
    if stage not in stages:
        raise ValueError(f"Stage {stage!r} missing from manifest.")
    locked = json.loads((ROOT / "protocol.json").read_bytes())
    if locked["client"] != protocol():
        raise ValueError("Model client settings differ from protocol.json.")
    freeze(target / "run_config.json", json_bytes({
        "side": "original", "stage": stage, "run": run,
        "sample_manifest_sha256": file_sha256(manifest_file), "client": locked["client"],
    }))
    trace_dir = target / "traces"
    trace_dir.mkdir(exist_ok=True)
    for variant in VARIANTS:
        gold = ROOT / "subsets" / stage / f"{variant}.jsonl"
        if file_sha256(gold) != manifest["subset_sha256"][stage][variant]:
            raise ValueError(f"Subset has changed: {gold}")
        freeze(target / f"{variant}_gold.jsonl", gold.read_bytes())
        predictions = []
        with gold.open(encoding="utf-8") as stream:
            for raw in stream:
                record = json.loads(raw)
                slug = task_slug(record, variant)
                prompt = render_prompt(record, variant)
                if digest(prompt.encode()) != manifest["records"][slug]["prompt_sha256"]:
                    raise ValueError(f"Prompt has changed for {slug}")
                # Only the rendered public input crosses this boundary. Each row is a fresh context.
                prediction = predict(prompt, trace_dir / f"{slug}.json")
                if prediction["id"] != record["id"]:
                    raise ValueError(f"Model returned a different question ID for {slug}; inspect its saved trace.")
                predictions.append(prediction)
                print(f"{variant} {len(predictions)}: {slug}", flush=True)
        expected = len(stages[stage]) * (2 if variant == "full" else 1)
        if len(predictions) != expected:
            raise RuntimeError(f"{variant}: expected {expected} predictions, got {len(predictions)}")
        output = target / f"{variant}_predictions.jsonl"
        freeze(output, b"".join((json.dumps(p, allow_nan=False) + "\n").encode() for p in predictions))
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            scores = Path(tmp) / "scores.json"
            subprocess.run([
                sys.executable, "-B", str(upstream / "evaluate_v1.0.py"),
                str(output), str(gold), "--output_filepath", str(scores),
            ], check=True)
            metrics = json.loads(scores.read_bytes())
            freeze(target / f"{variant}_metrics.json", json_bytes(metrics))
        print(f"{variant}: {metrics}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke9", "smoke3", "full"))
    parser.add_argument("run", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.stage != "full" and args.run != 1:
        parser.error("Use run 1 for the two preliminary stages.")
    target = ROOT / "runs" / args.stage / f"original-{args.run}"
    target.mkdir(parents=True, exist_ok=True)
    with (target / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another original runner is active in {target}\n")
        run_stage(args.stage, args.run, target)


if __name__ == "__main__":
    main()
