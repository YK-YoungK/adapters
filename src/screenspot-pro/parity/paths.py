"""Locate the ScreenSpot-Pro evaluator used by this parity experiment."""
import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ADAPTER = ROOT.parent
UPSTREAM_SHA = "dbe00114bc53a32c61c1a267786da85967710da8"
UPSTREAM_URL = "https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding.git"
DATASET_SHA = "210e78d3844251110bff86c95835ebd37a6930fa"
SOURCE_HASHES = {
    "eval_screenspot_pro.py": "a77c859775b33591b5619e8520c94702a53a1f9a29ada93e66744dbe23afe9dc",
    "model_factory.py": "462ef8a01a68149a8f65996b9d8666a67ab3331b72a4cdc96e0bf9b654d4024d",
    "models/gpt4x.py": "ee2ad40c652a996854207575cb20963ac83f26753a5cac4539032df5100c5e36",
}
CONFIG = ROOT / "toolchain" / "upstream-location.txt"
SNAPSHOT = ROOT / "toolchain" / "upstream"


def matches(path):
    return all((path / name).is_file() and
               hashlib.sha256((path / name).read_bytes()).hexdigest() == expected
               for name, expected in SOURCE_HASHES.items())


def source_paths():
    explicit = os.environ.get("SCREENSPOT_UPSTREAM", "")
    if explicit:
        source = Path(explicit).expanduser().resolve()
        if not (source / "models/gpt4x.py").is_file():
            raise ValueError("SCREENSPOT_UPSTREAM must contain models/gpt4x.py.")
        return [source]

    # Search nested extracted ZIPs and Git checkouts, skipping generated data.
    candidates = []
    for directory, children, files in os.walk(ADAPTER):
        children[:] = [name for name in children if not name.startswith(".") and
                       name not in {"__pycache__", "images", "datasets", "jobs", "node_modules"}]
        path = Path(directory)
        if "eval_screenspot_pro.py" in files and (path / "models/gpt4x.py").is_file():
            candidates.append(path)
            children.clear()
    return sorted(candidates)


def upstream():
    if CONFIG.is_file():
        root = (ADAPTER / CONFIG.read_text().strip()).resolve()
        if not matches(root):
            raise ValueError(f"Pinned upstream evaluator files changed or moved at {root}.")
        return root
    if matches(SNAPSHOT):
        return SNAPSHOT
    for path in source_paths():
        if matches(path):
            return path
    raise ValueError("Run bash setup.sh to prepare the pinned original evaluator.")


def initialize():
    if CONFIG.exists():
        return upstream()
    candidates = source_paths()
    root = next((p for p in candidates if matches(p)), SNAPSHOT)
    if root == SNAPSHOT and not matches(root):
        if root.exists() and any(root.iterdir()) and not (root / ".git").is_dir():
            raise ValueError(f"Cannot initialize the separate upstream snapshot in nonempty directory {root}.")
        root.mkdir(parents=True, exist_ok=True)
        # Fetch from the existing local repository when it already has the pin.
        source = UPSTREAM_URL
        for p in candidates:
            if (p / ".git").exists() and subprocess.run(
                    ["git", "-C", str(p), "cat-file", "-e", f"{UPSTREAM_SHA}^{{commit}}"],
                    stderr=subprocess.DEVNULL).returncode == 0:
                source = str(p)
                break
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "fetch", "--depth=1", "--no-tags", source, UPSTREAM_SHA], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "--detach", UPSTREAM_SHA], check=True)
        if not matches(root):
            raise ValueError("The upstream snapshot differs from the pinned evaluator sources.")
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(os.path.relpath(root, ADAPTER) + "\n")
    return root


if __name__ == "__main__":
    print(initialize())
