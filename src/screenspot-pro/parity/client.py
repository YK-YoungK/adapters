"""One frozen, one-call ScreenSpot-Pro GPT4X client for both harnesses."""
import argparse
import copy
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
PIN = ROOT / "protocol.json"
DEFAULT_URL = "https://app.ppapi.ai/v1"
TEAM_ROUTE = "deepseek-v4.1-flash"
AGENT = "screenspot-gpt4x@1.0.0"
TIMEOUT = 240
SOURCE_FILES = ["client.py", "prepare.py", "original.py", "harbor_side.py", "paths.py"]
sys.dont_write_bytecode = True


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, indent=2, allow_nan=False) + "\n").encode()


def frozen(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dump(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        tmp = Path(stream.name)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Conflicting existing evidence: {path}")
    finally:
        tmp.unlink()


def endpoint():
    url = os.environ.get("PARITY_BASE_URL", DEFAULT_URL).rstrip("/")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("Enter an HTTPS gateway URL with no credentials, fragment or query string.")
    return url


def sdk(url):
    import httpx
    from openai import OpenAI
    key = os.environ.get("PARITY_API_KEY", "").strip()
    if not key:
        raise ValueError("Set PARITY_API_KEY in this terminal first.")
    return OpenAI(api_key=key, base_url=url, timeout=TIMEOUT, max_retries=0,
                  http_client=httpx.Client(follow_redirects=False, timeout=TIMEOUT))


def gateway_error(error):
    # Never print credential headers, data URLs or a full request. SDK captures the body/status.
    body = getattr(error, "body", None)
    response = getattr(error, "response", None)
    if not body and response is not None:
        body = response.text
    if isinstance(body, dict):
        body = body.get("error", body)
    if isinstance(body, dict):
        body = {k: body[k] for k in ("code", "message", "type") if k in body}
    message = str(body or type(error).__name__)
    key = os.getenv("PARITY_API_KEY")
    if key:
        message = message.replace(key, "[redacted]")
    message = re.sub(r"data:image/[^\s,]+;base64,[A-Za-z0-9+/=]+", "[image omitted]", message)
    request_id = getattr(error, "request_id", None)
    if response is not None and not request_id:
        request_id = response.headers.get("x-new-api-request-id") or response.headers.get("cf-ray")
    return RuntimeError(f"Gateway HTTP {getattr(error, 'status_code', None) or 'connection error'}: "
                        f"{message[:1200]} (request ID: {request_id or 'unavailable'})")


def normalize_coordinates(text):
    """Allow ASCII spaces after commas only in the text passed to the extractors."""
    return re.sub(r", +", ",", text)


@lru_cache(maxsize=1)
def load_wrapper():
    from paths import upstream
    path = Path(upstream()) / "models/gpt4x.py"
    spec = importlib.util.spec_from_file_location("screenspot_pinned_gpt4x", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Keep the prompt, raw_response and upstream point/box precedence unchanged.
    extract_box = module.extract_first_bounding_box
    extract_point = module.extract_first_point
    module.extract_first_bounding_box = lambda text: extract_box(normalize_coordinates(text))
    module.extract_first_point = lambda text: extract_point(normalize_coordinates(text))
    return module


def sources():
    return {name: sha((ROOT / name).read_bytes()) for name in SOURCE_FILES}


def dated(snapshot):
    # Gateways use both compact YYMMDD (e.g. 261017) and YYYY-MM-DD revisions.
    return bool(re.search(r"(?<!\d)(?:\d{6}|20\d{2}[-_]?\d{2}[-_]?\d{2})(?!\d)", snapshot))


def check_lock():
    cfg = json.loads(PIN.read_bytes())
    if not dated(cfg["snapshot"]):
        raise ValueError("protocol.json must specify the dated response.model for this route.")
    if (cfg["kit_source_sha256"] != sources()
            or cfg["manifest_sha256"] != sha((ROOT / "manifest.json").read_bytes())
            or cfg["runtime"] != json.loads((ROOT / "runtime.json").read_bytes())):
        raise ValueError("The agent, manifest or recorded runtime differs from the locked experiment.")
    for env, field in (("PARITY_MODEL", "model"), ("PARITY_SNAPSHOT", "snapshot"), ("PARITY_BASE_URL", "base_url")):
        value = os.getenv(env, "").strip().rstrip("/")
        if value and value != cfg[field]:
            raise ValueError(f"{env} conflicts with protocol.json. Restore the locked value or unset the variable.")
    return cfg


def lock():
    if PIN.is_file():
        cfg = check_lock()
    else:
        model = os.getenv("PARITY_MODEL", "").strip()
        if not model:
            model = input(f"Exact gateway route [{TEAM_ROUTE}]: ").strip() or TEAM_ROUTE
        snapshot = os.getenv("PARITY_SNAPSHOT", "").strip()
        if not snapshot:
            snapshot = model if dated(model) else input("Confirmed dated response.model for this route: ").strip()
        if not dated(snapshot):
            raise ValueError("Set PARITY_SNAPSHOT to the dated response.model. A floating alias is insufficient.")
        cfg = {"agent": AGENT, "model": model, "snapshot": snapshot, "base_url": endpoint(),
               "parameters": {"temperature": 0.0, "max_tokens": 2048}, "turns": 1, "tools": [],
               "image": "upstream original dimensions, PIL RGB, PNG, inline base64; no explicit detail setting",
               "http_timeout_seconds": TIMEOUT, "max_retries": 0,
               "runtime": json.loads((ROOT / "runtime.json").read_bytes()),
               "manifest_sha256": sha((ROOT / "manifest.json").read_bytes()),
               "kit_source_sha256": sources()}
        frozen(PIN, cfg)
    print(f"Locked {cfg['model']} ({cfg['snapshot']}).")


def ground(instruction, image, trace):
    """Run the upstream prompt builder and save this side's own raw reply."""
    cfg = check_lock()
    return _ground(instruction, image, trace, cfg, sha(PIN.read_bytes()), ROOT / "returned-model.json")


def _ground(instruction, image, trace, cfg, protocol_hash, returned_file):
    import base64
    from openai import APIError
    trace, image = Path(trace), Path(image)
    image_hash = sha(image.read_bytes())

    class Completion:
        def create(self, **request):
            if ({k: request[k] for k in ("temperature", "max_tokens")} != cfg["parameters"]
                    or request["model"] != cfg["model"]):
                raise ValueError("Upstream request settings have changed.")
            brief = copy.deepcopy(request)
            image_item = brief["messages"][1]["content"][0]["image_url"]
            url = image_item["url"]
            prefix = "data:image/png;base64,"
            if not url.startswith(prefix):
                raise ValueError("Missing inline upstream PNG")
            wire_png_hash = sha(base64.b64decode(url[len(prefix):], validate=True))
            image_item["url"] = "sha256:" + wire_png_hash
            expected = {"protocol_sha256": protocol_hash, "image_sha256": image_hash,
                        "instruction_sha256": sha(instruction.encode()),
                        "request_sha256": sha(dump(request)), "sent_png_sha256": wire_png_hash,
                        "request_without_pixels": brief}
            if trace.is_file():
                saved = json.loads(trace.read_bytes())
                if any(saved.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Saved response belongs to a different request: {trace}")
                raw = saved["response"]
            else:
                try:
                    with sdk(cfg["base_url"]) as remote:
                        response = remote.chat.completions.create(**request)
                except APIError as exc:
                    raise gateway_error(exc) from None
                raw = response.model_dump(mode="json")
                frozen(trace, {**expected, "response": raw})
            if not raw.get("model"):
                raise ValueError(f"Gateway omitted response.model; see {trace}")
            if "snapshot" in cfg and raw["model"] != cfg["snapshot"]:
                raise ValueError(f"Gateway returned {raw['model']}, expected {cfg['snapshot']}. See {trace}")
            frozen(returned_file, {"model": raw["model"]})
            choice, = raw["choices"]
            text = choice["message"].get("content")
            if not isinstance(text, str) or choice.get("finish_reason") not in ("stop", "length"):
                raise ValueError(f"Incomplete/unsupported response at {trace}; inspect before retrying.")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    impl = load_wrapper().GPT4XModel
    agent = impl.__new__(impl)
    agent.model_name = cfg["model"]
    agent.override_generation_config = {"temperature": 0.0}
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=Completion()))
    return agent.ground_only_positive(instruction=instruction, image=str(image))


def models():
    from openai import APIError
    try:
        with sdk(endpoint()) as remote:
            ids = sorted({row.id for row in remote.models.list() if "deepseek" in row.id.lower()})
    except APIError as exc:
        raise gateway_error(exc) from None
    print("\n".join(ids) or "No DeepSeek routes were returned for this key.")


def probe():
    from PIL import Image, ImageDraw
    cfg = check_lock() if PIN.is_file() else {
        "model": os.getenv("PARITY_MODEL", "").strip() or TEAM_ROUTE,
        "base_url": endpoint(), "parameters": {"temperature": 0.0, "max_tokens": 2048},
    }
    # Diagnostic only. An undated route can be tested before formal protocol lock.
    identity = sha(dump({k: cfg[k] for k in ("model", "base_url", "parameters")}))
    dest = ROOT / "vision-probe" / identity[:16]
    dest.mkdir(parents=True, exist_ok=True)
    example = dest / "shapes.png"
    drawing = Image.new("RGB", (320, 240), "white")
    pen = ImageDraw.Draw(drawing)
    pen.rectangle((207, 34, 280, 103), fill="magenta")
    pen.rectangle((30, 155, 96, 219), fill="navy")
    drawing.save(example)
    result = _ground("Locate the solid magenta rectangle.", example, dest / "trace.json", cfg, identity, dest / "returned-model.json")
    point = result["point"]
    if not point or not (207 <= point[0]*320 <= 280 and 34 <= point[1]*240 <= 103):
        raise ValueError("The route replied, but its parsed point missed the rectangle. Inspect the saved trace in vision-probe/.")
    print("Vision probe passed with one image. The probe is excluded from parity scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("models", "lock", "probe"))
    action = parser.parse_args().command
    try:
        {"models": models, "lock": lock, "probe": probe}[action]()
    except (RuntimeError, OSError, ValueError) as e:
        sys.exit(str(e))
