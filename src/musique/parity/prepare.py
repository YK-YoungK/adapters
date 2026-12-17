"""Freeze MuSiQue's dev sample and verify original/Harbor input equality."""
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ADAPTER = ROOT.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ADAPTER / "src"))
from musique.adapter import (  # use the exact local branch's conversion code
    DATA_SHA256, TEMPLATE_DIR, UPSTREAM_REVISION, MuSiQueAdapter,
    data_filename, download_data, file_sha256, task_slug,
)

VARIANTS = ("ans", "full")
SEED = "musique-pr79-dev-v1"
MIRROR = (
    "https://huggingface.co/datasets/bdsaglam/musique/resolve/"
    "22873a405dd809893b22ada0b499299fb612d2df/"
)
ANSWERABILITY = {
    "ans": "The supplied paragraphs contain sufficient evidence to answer this question. Set `predicted_answerable` to `true`.",
    "full": "Decide whether the supplied paragraphs contain sufficient evidence to answer the question. Set `predicted_answerable` to `true` if they do, and `false` otherwise.",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def freeze(path, data):
    """Do not quietly replace a prior selection or a previously verified result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Frozen file differs: {path}. Inspect the changed inputs before proceeding.")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
        temp = Path(handle.name)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise RuntimeError(f"Another process created a different {path}.")
    finally:
        temp.unlink()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n").encode()


def upstream_root():
    value = os.environ.get("MUSIQUE_UPSTREAM")
    roots = [Path(value).expanduser().resolve()] if value else [
        path.parent for path in ADAPTER.glob("*/evaluate_v1.0.py") if path.parent != ROOT
    ]
    if len(roots) != 1 or not (roots[0] / "evaluate_v1.0.py").is_file():
        raise ValueError("Set MUSIQUE_UPSTREAM to your extracted/cloned MuSiQue directory containing evaluate_v1.0.py.")
    upstream = roots[0]
    reference = TEMPLATE_DIR / "tests" / "upstream"
    for path in [reference / "evaluate_v1.0.py", *sorted((reference / "metrics").glob("*.py"))]:
        other = upstream / path.relative_to(reference)
        if not other.is_file() or path.read_bytes() != other.read_bytes():
            raise ValueError(f"Official scorer differs at {other}. Use the scorer at upstream revision {UPSTREAM_REVISION}.")
    return upstream


def official_dir(upstream):
    value = os.environ.get("MUSIQUE_DATA_DIR")
    local = ROOT / "data" / "official"
    candidates = [Path(value).expanduser().resolve()] if value else [local, upstream / "data", ADAPTER / "data"]
    for candidate in candidates:
        if all((candidate / data_filename(v)).is_file() for v in VARIANTS):
            for variant in VARIANTS:
                path = candidate / data_filename(variant)
                if file_sha256(path) != DATA_SHA256["dev"][variant]:
                    raise ValueError(f"File differs from the pinned MuSiQue dev release: {path}")
            return candidate
    if value:
        raise ValueError(f"MUSIQUE_DATA_DIR must contain both official dev JSONLs: {value}")
    local.mkdir(parents=True, exist_ok=True)
    # A cached split may be complete even when the other split's download was interrupted.
    for variant in VARIANTS:
        path = local / data_filename(variant)
        if path.exists():
            if file_sha256(path) != DATA_SHA256["dev"][variant]:
                raise ValueError(f"Cached file differs from the official release: {path}")
            continue
        print(f"Downloading {path.name} to {local}", flush=True)
        with tempfile.TemporaryDirectory(dir=local) as td:
            temp = Path(td) / path.name
            try:
                with urllib.request.urlopen(MIRROR + path.name, timeout=90) as stream, temp.open("wb") as output:
                    shutil.copyfileobj(stream, output, length=1024 * 1024)
                if file_sha256(temp) != DATA_SHA256["dev"][variant]:
                    raise ValueError("Downloaded file failed the official SHA-256 check")
            except (OSError, http.client.HTTPException, ValueError) as exc:
                print(f"Dev-only mirror unavailable ({exc}). Falling back to the checksummed official archive.", flush=True)
                return download_data(local, "dev", VARIANTS)
            temp.replace(path)
    return local


def render_prompt(record, variant):
    # Build directly from the original JSONL; expose only public fields. No Harbor task is read.
    visible = {
        "id": record["id"], "question": record["question"],
        "paragraphs": [
            {key: para[key] for key in ("idx", "title", "paragraph_text")}
            for para in record["paragraphs"]
        ],
    }
    template = (TEMPLATE_DIR / "instruction.md").read_text(encoding="utf-8")
    return template.replace("{answerability_instruction}", ANSWERABILITY[variant]).replace(
        "{question_json}", json.dumps(visible, ensure_ascii=False, indent=2)
    )


def select_ids(ans_path):
    buckets = {2: [], 3: [], 4: []}
    with ans_path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            qid = record["id"]
            hop = len(record["question_decomposition"])
            if hop not in buckets or not re.match(rf"^{hop}hop", qid):
                raise ValueError(f"Inconsistent hop count for {qid}")
            buckets[hop].append(qid)
    if len({qid for ids in buckets.values() for qid in ids}) != 2417:
        raise ValueError("Expected 2,417 unique Ans dev question IDs.")
    ordered = {}
    for hop, ids in buckets.items():
        ordered[hop] = sorted(ids, key=lambda qid: (digest(f"{SEED}\n{qid}".encode()), qid))
    all_ids = [ordered[hop][i] for i in range(8) for hop in (2, 3, 4)]
    return {"smoke9": all_ids[:3], "smoke3": all_ids[3:4], "full": all_ids}


def read_selected(source, ids):
    selected = set(ids)
    records = {}
    for variant in VARIANTS:
        rows = []
        with (source / data_filename(variant)).open("rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                record = json.loads(raw)
                if record["id"] in selected:
                    rows.append((line_number, record, raw.rstrip(b"\r\n") + b"\n"))
        expected = 1 if variant == "ans" else 2
        if Counter(record["id"] for _, record, _ in rows) != {qid: expected for qid in ids}:
            raise ValueError(f"Missing or duplicate {variant} records.")
        if variant == "full":
            for qid in ids:
                flags = sorted(record["answerable"] for _, record, _ in rows if record["id"] == qid)
                if flags != [False, True]:
                    raise ValueError(f"Incomplete Full pair for {qid}")
        records[variant] = rows
    return records


def create_tasks(stage, ids, slugs, source):
    parent = ROOT / "tasks"
    parent.mkdir(exist_ok=True)
    target = parent / stage
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=parent) as td:
            staged = Path(td) / "tasks"
            if stage == "full":
                MuSiQueAdapter(staged, variant="both", split="dev", data_dir=source, task_ids=ids).run()
            else:
                staged.mkdir()
                for slug in slugs:
                    shutil.copytree(parent / "full" / slug, staged / slug)
            staged.rename(target)
    if {p.name for p in target.iterdir() if p.is_dir()} != set(slugs):
        raise ValueError(f"Wrong task directories in {target}")
    return target


def main():
    upstream = upstream_root()
    data = official_dir(upstream)
    stages = select_ids(data / data_filename("ans"))
    records = read_selected(data, stages["full"])
    manifest = {
        "seed": SEED, "selection": "ascending SHA256(seed + newline + id) per hop; interleave hops 2,3,4",
        "split": "dev", "data_sha256": DATA_SHA256["dev"], "upstream_revision": UPSTREAM_REVISION,
        "stages": stages, "records": {}, "subset_sha256": {},
    }
    for stage in ("full", "smoke9", "smoke3"):
        ids = stages[stage]
        subset = {v: [(n, r, raw) for n, r, raw in records[v] if r["id"] in ids] for v in VARIANTS}
        slugs = [task_slug(r, v) for v, rows in subset.items() for _, r, _ in rows]
        task_dir = create_tasks(stage, ids, slugs, data)
        hashes = {}
        for variant, rows in subset.items():
            strands = b"".join(raw for _, _, raw in rows)
            freeze(ROOT / "subsets" / stage / f"{variant}.jsonl", strands)
            hashes[variant] = digest(strands)
            for line_number, record, _ in rows:
                slug = task_slug(record, variant)
                task = task_dir / slug
                prompt = render_prompt(record, variant).encode()
                if prompt != (task / "instruction.md").read_bytes():
                    raise ValueError(f"Prompt mismatch on {stage}/{slug}")
                if record != json.loads((task / "tests/gold.json").read_bytes())["record"]:
                    raise ValueError(f"Gold mismatch on {stage}/{slug}")
                manifest["records"][slug] = {
                    "id": record["id"], "variant": variant, "source_line": line_number,
                    "prompt_sha256": digest(prompt),
                }
        manifest["subset_sha256"][stage] = hashes
        print(f"{stage}: {len(ids)} question IDs, {len(slugs)} records, both prompts and gold verified")
    freeze(ROOT / "manifest.json", json_bytes(manifest))
    print("Frozen IDs, source checksums, row numbers and prompt hashes in manifest.json")


if __name__ == "__main__":
    main()
