#!/usr/bin/env bash
# Run inside src/musique/parity. All project writes stay in this directory.
set -euo pipefail
cd "$(dirname "$0")"
parity_dir=$(pwd -P)
adapter_dir=$(cd .. && pwd -P)
harbor_dir="$parity_dir/toolchain/harbor"
venv="$parity_dir/.venv"
mode=${1:-setup}
case "$mode" in setup|--check) ;; *) echo "Usage: bash setup.sh [--check]" >&2; exit 2 ;; esac

if [[ ! -f "$adapter_dir/src/musique/adapter.py" || ! -f "$adapter_dir/uv.lock" ]]; then
    echo "Run setup.sh from the adapter's src/musique/parity directory." >&2
    exit 1
fi
for program in git uv docker; do
    command -v "$program" >/dev/null || { echo "Install $program and re-run setup." >&2; exit 1; }
done
git -C "$adapter_dir" rev-parse --verify HEAD >/dev/null
docker info >/dev/null
docker compose version >/dev/null
export PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$parity_dir/toolchain/uv-cache"
export UV_PYTHON_INSTALL_DIR="$parity_dir/toolchain/python"
export UV_PROJECT_ENVIRONMENT="$venv"
if [[ "$mode" = "--check" && ! -f runtime.json ]]; then
    echo "Run bash setup.sh once to initialize the toolchain." >&2
    exit 1
fi

if [[ ! -f runtime.json ]]; then
    mkdir -p toolchain
    # Reproduce the recorded Harbor 0.28.0 runtime unless a new experiment pins another commit.
    harbor_sha=${PARITY_HARBOR_SHA:-88861296dea0a2271f063ccf2fb219b94c2fe284}
    if [[ ! "$harbor_sha" =~ ^[0-9a-f]{40}$ ]]; then
        echo "PARITY_HARBOR_SHA must be a full Harbor commit SHA." >&2
        exit 1
    fi
    if [[ ! -d "$harbor_dir/.git" ]] || ! git -C "$harbor_dir" rev-parse --verify HEAD >/dev/null 2>&1; then
        git init -q "$harbor_dir"
        git -C "$harbor_dir" fetch --depth 1 https://github.com/harbor-framework/harbor.git "$harbor_sha"
        git -C "$harbor_dir" checkout --detach "$harbor_sha"
    elif [[ "$(git -C "$harbor_dir" rev-parse HEAD)" != "$harbor_sha" ]]; then
        echo "Existing Harbor checkout differs from $harbor_sha. Use a fresh toolchain directory." >&2
        exit 1
    fi
    git ls-remote https://github.com/harbor-framework/adapters.git refs/heads/main > toolchain/guide-ref.txt
    test -s toolchain/guide-ref.txt

    uv sync --project "$harbor_dir" --python 3.12 --locked --no-default-groups --no-editable
    uv export --project "$adapter_dir" --python 3.12 --locked --no-emit-project --no-hashes \
        --no-header --no-annotate --format requirements.txt > toolchain/adapter-pins.txt
    # Both projects have committed locks. Keep Harbor's already installed versions
    # where they overlap, and use the adapter lock for additional downloader deps.
    "$venv/bin/python" - <<'PY'
from importlib.metadata import distributions
from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
active = {canonicalize_name(d.metadata["Name"]): d.version for d in distributions()}
for line in Path("toolchain/adapter-pins.txt").read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    req = Requirement(line)
    if req.marker and not req.marker.evaluate():
        continue
    name = canonicalize_name(req.name)
    if name not in active:
        [exact] = req.specifier
        if exact.operator != "==":
            raise ValueError(f"Expected exact version for {name}")
        active[name] = exact.version
Path("toolchain/combined-pins.txt").write_text(
    "".join(f"{name}=={version}\n" for name, version in sorted(active.items())))
PY
    uv pip install --python "$venv/bin/python" -c toolchain/combined-pins.txt "$adapter_dir"
    uv pip check --python "$venv/bin/python"
    base_image=$(awk '$1 == "FROM" {print $2; exit}' "$adapter_dir/src/musique/task-template/environment/Dockerfile")
    docker image inspect "$base_image" >/dev/null 2>&1 || docker pull "$base_image"
fi

"$venv/bin/python" - <<'PY'
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import distributions, version
from pathlib import Path
from prepare import ADAPTER, UPSTREAM_REVISION, upstream_root

def output(*args):
    return subprocess.check_output(args, text=True).strip()

def revision(path):
    return output("git", "-C", str(path), "rev-parse", "HEAD")

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dockerfile_base(path):
    return next(line.split()[1] for line in path.read_text().splitlines() if line.startswith("FROM "))

harbor = Path("toolchain/harbor")
template = ADAPTER / "src/musique/task-template"
upstream = upstream_root()
base = dockerfile_base(template / "environment/Dockerfile")
if base != dockerfile_base(template / "tests/Dockerfile"):
    raise SystemExit("Unexpected difference between the agent and verifier base images.")
image = json.loads(output("docker", "image", "inspect", base))[0]
adapter_diff = subprocess.check_output(["git", "-C", str(ADAPTER), "diff", "--no-ext-diff", "HEAD", "--", "."])
packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())
record = {
    "harbor_sha": revision(harbor), "harbor_version": version("harbor"),
    "harbor_cli": output(str(Path(sys.executable).parent / "harbor"), "--version"),
    "harbor_lock_sha256": file_hash(harbor / "uv.lock"),
    "adapter_sha": revision(ADAPTER), "adapter_version": version("harbor-musique-adapter"),
    "adapter_worktree_diff_sha256": hashlib.sha256(adapter_diff).hexdigest(),
    "adapter_lock_sha256": file_hash(ADAPTER / "uv.lock"),
    "guide_sha": Path("toolchain/guide-ref.txt").read_text().split()[0],
    "upstream_scorer_revision": UPSTREAM_REVISION,
    "upstream_checkout_sha": revision(upstream) if (upstream / ".git").exists() else None,
    "python": platform.python_version(), "uv": output("uv", "--version"),
    "gdown": version("gdown"), "packages": packages,
    "docker_engine_version": output("docker", "version", "--format", "{{.Server.Version}}"),
    "docker_compose_version": output("docker", "compose", "version", "--short"),
    "docker_base_tag": base, "docker_base_id": image["Id"],
    "docker_repo_digests": sorted(image.get("RepoDigests") or []),
    "docker_platform": f"{image['Os']}/{image['Architecture']}",
}
pin = Path("runtime.json")
if pin.exists():
    previous = json.loads(pin.read_text())
    differences = [key for key, value in record.items() if previous.get(key) != value]
    if differences:
        raise SystemExit("Runtime changed since setup (" + ", ".join(differences) +
                         "). Restore the recorded settings before continuing this experiment.")
    print("Runtime matches runtime.json.")
else:
    record["created_at"] = datetime.now(timezone.utc).isoformat()
    temp = pin.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(pin)
    print(f"Locked Harbor {record['harbor_sha']}, adapter {record['adapter_sha']} and image {record['docker_base_id']}.")
PY
echo "Activate the toolchain in this shell with: source .venv/bin/activate"
