#!/usr/bin/env bash
# Invoked with bash from macOS, Linux, or WSL.
set -euo pipefail
cd "$(dirname "$0")"
kit=$(pwd -P)
adapter_dir=$(cd .. && pwd -P)
harbor_dir="$kit/toolchain/harbor"
# The recorded experiment used Harbor 0.28.0 and its schema v2 job config.
harbor_commit=7092ff0baa2fc6a7f094b83306de7ab616d03f02
venv="$kit/.venv"
mode=${1:-setup}
case "$mode" in setup|--check) ;; *) echo "Usage: bash setup.sh [--check]" >&2; exit 2 ;; esac
[[ -f "$adapter_dir/src/screenspot_pro/adapter.py" ]] || {
    echo "Run setup.sh in the adapter checkout at src/screenspot-pro/parity." >&2; exit 1; }
for command in git uv docker; do
    command -v "$command" >/dev/null || { echo "Install $command and re-run setup." >&2; exit 1; }
done
docker info >/dev/null
docker compose version >/dev/null
export PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$kit/toolchain/uv-cache" UV_PYTHON_INSTALL_DIR="$kit/toolchain/python"
export UV_PROJECT_ENVIRONMENT="$venv"
export HF_HOME="$kit/toolchain/hf-cache" TORCH_HOME="$kit/toolchain/torch-cache"
if [[ "$mode" == "--check" && ! -f runtime.json ]]; then
    echo "Initialize the private toolchain with bash setup.sh first." >&2; exit 1
fi
if [[ ! -f runtime.json ]] && ! git --git-dir="$harbor_dir/.git" rev-parse --verify HEAD >/dev/null 2>&1; then
    git init -q "$harbor_dir"
    git -C "$harbor_dir" fetch --depth=1 --no-tags https://github.com/harbor-framework/harbor.git "$harbor_commit"
    git -C "$harbor_dir" checkout -q --detach "$harbor_commit"
fi
[[ "$(git -C "$harbor_dir" rev-parse HEAD)" == "$harbor_commit" ]] || {
    echo "Expected Harbor $harbor_commit. Use a fresh checkout to preserve the existing run." >&2; exit 1; }
if [[ ! -f runtime.json ]]; then
    # Recent cryptography releases must be built from source on Intel macOS.
    # Respect existing OpenSSL settings, or use an installed Homebrew prefix.
    if [[ "$(uname -s)/$(uname -m)" == Darwin/x86_64 && -z "${OPENSSL_DIR:-}" ]] && command -v brew >/dev/null; then
        ssl_prefix=$(brew --prefix openssl@3 2>/dev/null || true)
        if [[ -n "$ssl_prefix" && -d "$ssl_prefix/include/openssl" ]]; then export OPENSSL_DIR="$ssl_prefix"; fi
    fi
    uv sync --project "$harbor_dir" --python 3.12 --locked --no-default-groups --no-editable
    "$venv/bin/python" paths.py
    # Lock the real upstream's import dependencies in the same host interpreter
    # as Harbor. Both paths run the hosted GPT wrapper and download no weights.
    "$venv/bin/python" - <<'PY'
import platform
import tomllib
from importlib.metadata import distributions
from pathlib import Path
direct = {"pillow", "openai", "huggingface-hub", "tqdm", "transformers", "torch"}
harbor_lock = tomllib.loads(Path("toolchain/harbor/uv.lock").read_text())["package"]
adapter_lock = tomllib.loads(Path("../uv.lock").read_text())["package"]
known = {}
for package in adapter_lock + harbor_lock:
    if package["name"] in direct:
        known[package["name"]] = package["version"]
if direct - known.keys():
    raise ValueError(f"Dependency pin missing: {direct - known.keys()}")
if platform.system() == "Darwin" and platform.machine() == "x86_64":
    known["torch"] = "2.2.2"  # last official macOS Intel wheel
    known["numpy"] = "1.26.4"  # NumPy ABI available when 2.2.2 was built
Path("toolchain/model.in").write_text("".join(f"{k}=={v}\n" for k,v in sorted(known.items())))
Path("toolchain/harbor-packages.txt").write_text("".join(
    f"{dist.metadata['Name']}=={dist.version}\n" for dist in distributions()))
PY
    torch_opts=()
    if [[ "$(uname -s)" != Darwin ]]; then torch_opts=(--torch-backend cpu); fi
    if [[ ! -s toolchain/model-pins.txt ]]; then
        uv pip compile --python "$venv/bin/python" -c toolchain/harbor-packages.txt \
            ${torch_opts[@]+"${torch_opts[@]}"} --generate-hashes --no-header --no-annotate \
            toolchain/model.in --output-file toolchain/model-pins.tmp >/dev/null
        mv toolchain/model-pins.tmp toolchain/model-pins.txt
    fi
    uv pip install --python "$venv/bin/python" ${torch_opts[@]+"${torch_opts[@]}"} \
        --require-hashes -r toolchain/model-pins.txt
    uv pip install --python "$venv/bin/python" --no-deps "$adapter_dir"
    uv pip check --python "$venv/bin/python"
    for role in environment tests; do
        dockerfile="$adapter_dir/src/screenspot_pro/task-template/$role/Dockerfile"
        base=$(awk '$1 == "FROM" {print $2; exit}' "$dockerfile")
        docker image inspect "$base" >/dev/null 2>&1 || docker pull "$base"
    done
fi

"$venv/bin/python" - <<'PY'
import hashlib
import importlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import distributions, version
from pathlib import Path
from paths import ADAPTER, DATASET_SHA, UPSTREAM_SHA, SOURCE_HASHES, upstream

def output(*args):
    return subprocess.check_output(args, text=True).strip()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

harbor = Path("toolchain/harbor")
source = upstream()
template = ADAPTER / "src/screenspot_pro/task-template"
images = {}
for role, subdir in [("agent", "environment"), ("verifier", "tests")]:
    dockerfile = template / subdir / "Dockerfile"
    tag = next(line.split()[1] for line in dockerfile.read_text().splitlines() if line.startswith("FROM "))
    data = json.loads(output("docker", "image", "inspect", tag))[0]
    images[role] = {"dockerfile_sha256": sha(dockerfile), "base_tag": tag, "image_id": data["Id"],
                    "repo_digests": sorted(data.get("RepoDigests") or []),
                    "platform": f"{data['Os']}/{data['Architecture']}"}
# Import the exact class and evaluator without constructing an API client.
sys.path.insert(0, str(source))
factory = importlib.import_module("models.gpt4x").GPT4XModel
evaluator = importlib.import_module("eval_screenspot_pro")
if not callable(factory.ground_only_positive) or not callable(evaluator.eval_sample_positive_gt):
    raise SystemExit("Upstream positive-grounding imports did not match.")
if "separate" not in (template / "task.toml").read_text():
    raise SystemExit("Adapter task template lacks separate verifier mode.")
from screenspot_pro.adapter import DATASET_REVISION, UPSTREAM_REVISION
if (DATASET_SHA, UPSTREAM_SHA) != (DATASET_REVISION, UPSTREAM_REVISION):
    raise SystemExit("The adapter source and dataset pins differ from the parity kit.")
# An exported reproduction directory can be outside Git or inside a dataset clone.
guide = ADAPTER.parent.parent / "docs/adapters.mdx"
checkout = guide.is_file() and subprocess.run(
    ["git", "-C", str(ADAPTER), "rev-parse", "--verify", "HEAD"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
).returncode == 0
record = {
    "harbor_sha": output("git", "-C", str(harbor), "rev-parse", "HEAD"),
    "harbor_version": version("harbor"), "harbor_lock_sha256": sha(harbor / "uv.lock"),
    "harbor_cli": output(str(Path(sys.executable).parent / "harbor"), "--version"),
    "adapter_sha": output("git", "-C", str(ADAPTER), "rev-parse", "HEAD") if checkout else None,
    "adapter_source_sha256": {str(p.relative_to(ADAPTER)): sha(p)
                              for p in sorted((ADAPTER / "src/screenspot_pro").rglob("*"))
                              if p.is_file() and "__pycache__" not in p.parts},
    "adapter_lock_sha256": sha(ADAPTER / "uv.lock"),
    "adapter_worktree_diff_sha256": hashlib.sha256(subprocess.check_output(
            ["git", "-C", str(ADAPTER), "diff", "--no-ext-diff", "HEAD", "--", "."])).hexdigest() if checkout else None,
    "guide_sha": output("git", "-C", str(ADAPTER), "log", "-1", "--format=%H", "--", "../../docs/adapters.mdx") if checkout else None,
    "upstream_sha": UPSTREAM_SHA, "upstream_files_sha256": SOURCE_HASHES,
    "dataset_sha": DATASET_SHA,
    "python": platform.python_version(), "uv": output("uv", "--version"),
    "packages": sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()),
    "host_model_lock_sha256": sha(Path("toolchain/model-pins.txt")),
    "docker_engine": output("docker", "version", "--format", "{{.Server.Version}}"),
    "docker_compose": output("docker", "compose", "version", "--short"),
    "images": images,
}
pin = Path("runtime.json")
if pin.exists():
    previous = json.loads(pin.read_text())
    changed = [key for key in record if previous.get(key) != record[key]]
    if changed:
        raise SystemExit("Runtime differs from the recorded experiment: " + ", ".join(changed))
    print("Runtime matches runtime.json.")
else:
    record["created_at"] = datetime.now(timezone.utc).isoformat()
    temp = pin.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(pin)
    print(f"Locked Harbor {record['harbor_sha']} and upstream evaluator {UPSTREAM_SHA}.")
PY
echo "Activate this environment with: source .venv/bin/activate"
