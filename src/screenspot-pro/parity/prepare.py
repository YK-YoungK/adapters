"""Freeze the English parity sample and materialize both harness inputs."""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import Template
from urllib.parse import quote

from screenspot_pro.adapter import (
    DATASET_REPO, DATASET_REVISION, TEMPLATE_DIR, ScreenSpotProAdapter, task_id_for,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REV = "210e78d3844251110bff86c95835ebd37a6930fa"
SEED = 42


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing file disagrees with pinned preparation: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def read_remote(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if attempt == 3 or exc.code not in (408, 429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)


def tree(directory):
    url = f"https://huggingface.co/api/datasets/{DATASET_REPO}/tree/{REV}/{quote(directory)}?limit=1000"
    entries = json.loads(read_remote(url))
    if len(entries) >= 1000:
        raise ValueError(f"Unexpected pagination at frozen revision: {directory}")
    return {e["path"]: e for e in entries if e["type"] == "file"}


def fetch(entry):
    relative = entry["path"]
    path = DATA / relative
    payload = path.read_bytes() if path.is_file() else read_remote(
        f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{REV}/{quote(relative)}"
    )
    if len(payload) != entry["size"]:
        raise ValueError(f"Size mismatch for {relative}")
    if "lfs" in entry:
        actual = hashlib.sha256(payload).hexdigest()
        expected = entry["lfs"]["oid"]
    else:
        actual = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
        expected = entry["oid"]
    if actual != expected:
        raise ValueError(f"Pinned source hash mismatch for {relative}")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            output.write(payload)
        Path(output.name).replace(path)
    return path


def draw(samples):
    """Sample uniformly, rejecting draws that miss the preregistered coverage."""
    ordered = sorted(samples, key=lambda row: row["id"])
    if len(ordered) != 1581 or len({r["id"] for r in ordered}) != 1581:
        raise ValueError("Expected 1,581 unique English source records")
    groups = {r["group"] for r in ordered}
    types = {r["ui_type"] for r in ordered}
    if len(groups) != 6 or types != {"icon", "text"}:
        raise ValueError(f"Unexpected groups or UI types: {groups}, {types}")
    strata = set(itertools.product(groups, types))
    rng = random.Random(SEED)
    while True:
        full = rng.sample(ordered, 50)
        if {(r["group"], r["ui_type"]) for r in full} == strata:
            break
    while True:
        smoke = rng.sample(full, 8)
        if {r["group"] for r in smoke} == groups and {r["ui_type"] for r in smoke} == types:
            break
    return {"smoke8": smoke, "full": full}


def prepare():
    if DATASET_REPO != "likaixin/ScreenSpot-Pro" or DATASET_REVISION != REV:
        raise ValueError("This kit expects the ScreenSpot-Pro adapter/dataset revision from PR #94")
    with ThreadPoolExecutor(max_workers=5) as pool:
        annotation_assets = [e for name, e in tree("annotations").items() if name.endswith(".json")]
        annotation_paths = sorted(pool.map(fetch, annotation_assets))
        if set(annotation_paths) != set((DATA / "annotations").glob("*.json")):
            raise ValueError("Unexpected local annotations in the pinned dataset directory")
        source = {}
        for path in annotation_paths:
            source[path.name] = json.loads(path.read_text(encoding="utf-8"))
        samples = ScreenSpotProAdapter(ROOT / "tasks/full", dataset_dir=DATA).load_samples()
        selected = draw(samples)
        unique_keys = {(row["instruction"], row["img_filename"]) for row in selected["full"]}
        if len(unique_keys) != 50:
            raise ValueError("Ambiguous (instruction, source image) in the frozen sample")
        images = {f"images/{r['img_filename']}" for r in selected["full"]}
        directories = sorted({str(Path(filename).parent.as_posix()) for filename in images})
        metadata = {}
        for entries in pool.map(tree, directories):
            metadata.update(entries)
        list(pool.map(fetch, [metadata[name] for name in sorted(images)]))
    records = []
    for sample in selected["full"]:
        record = {k: sample[k] for k in ("id", "task_id", "group", "ui_type", "annotation_file", "img_filename", "img_size", "bbox")}
        picture = DATA / "images" / record["img_filename"]
        record["image_sha256"] = hashlib.sha256(picture.read_bytes()).hexdigest()
        record["instruction_sha256"] = hashlib.sha256(sample["instruction"].encode()).hexdigest()
        records.append(record)

    annotation_sha256 = {}
    template = Template((TEMPLATE_DIR / "instruction.md").read_text(encoding="utf-8"))
    for stage, rows in selected.items():
        ids = {row["id"] for row in rows}
        dest = ROOT / "tasks" / stage
        adapter = ScreenSpotProAdapter(dest, dataset_dir=DATA, language="en", task_ids=sorted(ids))
        # fetch() verified these local bytes against the objects at this exact Hub revision.
        adapter.resolved_revision = REV
        adapter.run()
        if {p.name for p in dest.iterdir() if p.is_dir()} != {r["task_id"] for r in rows}:
            raise ValueError(f"Unexpected Harbor task directory in {dest}")
        annotations = ROOT / "subsets" / stage / "annotations"
        expected_names = set()
        for name, original_rows in source.items():
            kept = [r for r in original_rows if r["id"] in ids]
            if kept:
                expected_names.add(name)
                dump(annotations / name, kept)
        if {p.name for p in annotations.glob("*.json")} != expected_names:
            raise ValueError(f"Unexpected subset annotation files at {annotations}")
        annotation_sha256[stage] = {
            name: hashlib.sha256((annotations / name).read_bytes()).hexdigest()
            for name in sorted(expected_names)
        }
        for row in rows:
            task = dest / task_id_for(row["id"], "en")
            task_prompt = (task / "instruction.md").read_text(encoding="utf-8")
            if task_prompt != template.substitute(instruction=row["instruction"]):
                raise ValueError(f"Generated instruction differs from original: {task.name}")
            picture = DATA / "images" / row["img_filename"]
            if picture.read_bytes() != (task / "environment" / f"screenshot-{task.name}.png").read_bytes():
                raise ValueError(f"Generated PNG differs from original: {task.name}")
            gold = json.loads((task / "tests" / f"expected-{task.name}.json").read_text())
            if gold != {k: row[k] for k in ("id", "bbox", "img_size")}:
                raise ValueError(f"Generated gold differs from original: {task.name}")
            meta = tomllib.loads((task / "task.toml").read_text())["metadata"]
            if meta["upstream_id"] != row["id"] or meta["dataset_revision"] != REV or meta["language"] != "en":
                raise ValueError(f"Generated metadata differs from pinned input: {task.name}")
    dump(ROOT / "manifest.json", {
        "dataset_repo": DATASET_REPO, "dataset_revision": REV, "seed": SEED,
        "language": "en", "population": 1581,
        "stages": {stage: [r["id"] for r in rows] for stage, rows in selected.items()},
        "records": records, "annotation_sha256": annotation_sha256,
    })
    print(f"Verified 50 English tasks and 8 nested sanity tasks against {len(images)} source PNGs.")
    print(f"Frozen IDs and input hashes: {ROOT / 'manifest.json'}")


if __name__ == "__main__":
    prepare()
