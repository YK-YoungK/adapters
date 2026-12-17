"""Run the selected rows with the pinned original evaluator and shared vision client."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

sys.dont_write_bytecode = True
from client import ROOT, sha, ground, frozen, check_lock
from paths import upstream


def read(p):
    return json.loads(p.read_bytes())


def run(stage, number, out):
    cfg = check_lock()
    sys.path.insert(0, str(upstream()))
    import eval_screenspot_pro as official
    manifest = read(ROOT / "manifest.json")
    selected = set(manifest["stages"][stage])
    rows = {r["id"]: r for r in manifest["records"] if r["id"] in selected}
    annotations = ROOT / "subsets" / stage / "annotations"
    files = sorted(annotations.glob("*.json"))
    image_root = ROOT / "data/images"
    ordered = []
    for path in files:
        if sha(path.read_bytes()) != manifest["annotation_sha256"][stage][path.name]:
            raise ValueError(f"Original subset annotations changed: {path}")
        for sample in read(path):
            row = rows[sample["id"]]
            if (sample["img_filename"] != row["img_filename"] or
                    sha(sample["instruction"].encode()) != row["instruction_sha256"]):
                raise ValueError(f"Original example differs from manifest: {sample['id']}")
            ordered.append(row)
    if len(ordered) != len(selected) or {r["id"] for r in ordered} != selected:
        raise ValueError("Incorrect original-side coverage.")
    called = []

    class SharedModel:
        def ground_only_positive(self, instruction, image):
            row = ordered[len(called)]
            img = Path(image)
            if (img.relative_to(image_root).as_posix() != row["img_filename"]
                    or sha(img.read_bytes()) != row["image_sha256"]
                    or sha(instruction.encode()) != row["instruction_sha256"]):
                raise ValueError(f"Original evaluator supplied changed input: {row['id']}")
            prediction = ground(instruction, img, out / "traces" / (row["task_id"] + ".json"))
            called.append(row["id"])
            return prediction

    official.build_model = lambda args: SharedModel()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        log = Path(tmp) / "official.json"
        args = SimpleNamespace(model_type="gpt4o", model_name_or_path=cfg["model"],
                               screenspot_imgs=str(image_root), screenspot_test=str(annotations),
                               task=",".join(p.stem for p in files), gt_type="positive", language="en",
                               inst_style="instruction", log_path=str(log))
        official.main(args)
        report = read(log)
    if called != [r["id"] for r in ordered]:
        raise ValueError("Wrong set of model calls.")
    scores = {}
    for row, detail in zip(ordered, report["details"], strict=True):
        slug = row["task_id"]
        trace = read(out / "traces" / f"{slug}.json")
        if (detail["id"] != row["id"] or detail["correctness"] not in {"correct","wrong","wrong_format"}
                or detail["raw_response"] != trace["response"]["choices"][0]["message"]["content"]):
            raise ValueError(f"Mismatched official report for {slug}")
        scores[slug] = int(detail["correctness"] == "correct")
    overall = report["metrics"]["overall"]
    if (len(scores) != len(selected) or overall["num_total"] != len(scores)
            or overall["num_correct_action"] != sum(scores.values())
            or overall["action_acc"] != sum(scores.values()) / len(scores)):
        raise ValueError("Official accuracy differs from item scores.")
    frozen(out / "official.json", report)
    frozen(out / "scores.json", scores)
    print(f"Original {stage} run {number}: {sum(scores.values())}/{len(scores)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke8","full"))
    parser.add_argument("run", type=int, choices=(1,2,3))
    a = parser.parse_args()
    if a.stage == "smoke8" and a.run != 1:
        parser.error("Use run 1 for smoke8.")
    dest = ROOT / "runs" / a.stage / f"original-{a.run}"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.stage, a.run, dest)
