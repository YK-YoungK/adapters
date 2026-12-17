"""Identical single-turn HTTPS client for both sides of the MuSiQue experiment."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
VERSION = "1.0.0"
AGENT_NAME = "musique-one-call"
DEFAULT_BASE = "https://app.ppapi.ai/v1"
SYSTEM = (
    "Answer the MuSiQue task using only the supplied question and paragraphs. "
    "Return exactly one JSON object with the requested fields. The caller will "
    "write your response to /workspace/prediction.json for you."
)
PARAMS = {"temperature": 0, "max_tokens": 65536, "n": 1, "stream": False,  "thinking": {"type": "disabled"},
}
TIMEOUT = 480


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
        temporary = Path(tmp.name)
    try:
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if json.loads(path.read_text()) != value:
                    raise ValueError(f"Existing evidence differs: {path}")
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def base_url():
    url = os.environ.get("PARITY_BASE_URL", DEFAULT_BASE).rstrip("/")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("PARITY_BASE_URL must be an HTTPS base URL without credentials, fragments or query parameters.")
    return url


def protocol():
    model = os.environ.get("PARITY_MODEL", "").strip()
    if not model:
        raise ValueError("Export PARITY_MODEL with the exact 2077 route.")
    snapshot = os.environ.get("PARITY_SNAPSHOT", "").strip()
    if not re.search(r"-(?:[0-9]{6}|[0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2})$", snapshot):
        raise ValueError("Set PARITY_SNAPSHOT to the confirmed dated response.model ID, e.g. deepseek-v4-1-flash-261017.")
    return {
        "agent": f"{AGENT_NAME}@{VERSION}", "model": model, "snapshot": snapshot,
        "endpoint": base_url(), "system": SYSTEM, "parameters": PARAMS,
        "turns": 1, "tools": [], "request_timeout_seconds": TIMEOUT,
        "automatic_retries": 0, "client_sha256": digest(Path(__file__).read_bytes()),
    }


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("The gateway sent a redirect. Check the API base URL supplied with the key.")


def gateway(path, body=None):
    key = os.environ.get("PARITY_API_KEY", "").strip()
    if not key:
        raise ValueError("PARITY_API_KEY is missing from this shell.")
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    request = urllib.request.Request(base_url() + path, data=data, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json",
        "Accept": "application/json", "User-Agent": f"{AGENT_NAME}/{VERSION}",
    })
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=TIMEOUT) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"2077 returned HTTP {error.code} for {path}. Check route, access, limits and gateway logs.") from None


def visible_id(prompt):
    _, marker, rest = prompt.partition("\n```json\n")
    if not marker:
        raise ValueError("Missing public JSON block in task instruction.")
    # Parse one complete JSON object, even when paragraph text contains backticks.
    visible, _ = json.JSONDecoder().raw_decode(rest)
    return visible["id"]


def parse_response(response, expected_id):
    choice, = response["choices"]
    if choice.get("finish_reason") != "stop":
        raise ValueError(f"Incomplete response: finish_reason={choice.get('finish_reason')!r}")
    content = choice["message"]["content"].strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", content, flags=re.DOTALL | re.IGNORECASE)
    out = json.loads(fence.group(1) if fence else content)
    if (not isinstance(out, dict) or out.get("id") != expected_id
        or not isinstance(out.get("predicted_answer"), str)
        or type(out.get("predicted_answerable")) is not bool
        or not isinstance(out.get("predicted_support_idxs"), list)
        or any(type(i) is not int for i in out["predicted_support_idxs"])):
        raise ValueError("Invalid MuSiQue prediction ID or output schema. Inspect the saved response.")
    return {k: out[k] for k in ("id", "predicted_answer", "predicted_support_idxs", "predicted_answerable")}


def predict(prompt, trace_path):
    trace_path = Path(trace_path)
    cfg = protocol()
    if cfg != json.loads((ROOT / "protocol.json").read_text())["client"]:
        raise ValueError("Run settings differ from protocol.json. Restore the frozen settings before resuming.")
    body = {"model": cfg["model"], **PARAMS, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
    ]}
    expected_id = visible_id(prompt)
    if trace_path.exists():
        trace = json.loads(trace_path.read_text())
        if trace["request"] != body or trace["protocol"] != cfg:
            raise ValueError(f"Existing response belongs to a different request: {trace_path}")
        response = trace["response"]
    else:
        response = gateway("/chat/completions", body)
        write_json(trace_path, {
            "protocol": cfg, "request": body, "response": response,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }, immutable=True)
    returned_model = response.get("model")
    if returned_model != cfg["snapshot"]:
        raise ValueError(
            f"Requested {cfg['model']!r}, expected snapshot {cfg['snapshot']!r}, "
            f"got response.model={returned_model!r}. Inspect {trace_path}."
        )
    write_json(ROOT / "returned-model.json", {
        "requested_model": cfg["model"], "model": returned_model,
    }, immutable=True)
    try:
        return parse_response(response, expected_id)
    except (KeyError, IndexError, AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"Unusable saved model output at {trace_path}. {error}") from None


def entry():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("models", "lock"))
    args = parser.parse_args()
    if args.action == "models":
        ids = sorted(row["id"] for row in gateway("/models")["data"] if "deepseek" in row["id"].lower())
        print("\n".join(ids) or "No DeepSeek routes visible to this key.")
        return
    cfg = protocol()
    runtime = json.loads((ROOT / "runtime.json").read_text())
    write_json(ROOT / "protocol.json", {"client": cfg, "runtime": runtime}, immutable=True)
    print(f"Locked {cfg['model']} / {cfg['snapshot']}; {cfg['agent']}. Credentials stay in your environment.")


if __name__ == "__main__":
    entry()
