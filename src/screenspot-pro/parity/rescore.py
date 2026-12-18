"""Regrade PR #94's archived replies without changing the evidence or calling a model."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
from pathlib import Path
import runpy
from statistics import mean
import sys

from client import ROOT, load_wrapper, sha
from paths import upstream
from report import SIDES, check, collect_native_results, compare_pair, dataset, read, summarize, write

# The archived protocol recorded a floating alias even in its snapshot field.
# Pin the exact legacy protocol and check the dated response.model on all traces.
PROTOCOL_SHA = "968a86ded52eb5c17663768b825c7418ed8bac72ae731d108ea3372a82368882"
MODEL = "deepseek-v4-1-flash-261017"


def classify(row, raw, wrapper, official, verifier):
    """Cross-check both implementations on every reply, including misses."""
    bbox = wrapper.extract_first_bounding_box(raw)
    point = wrapper.extract_first_point(raw)
    if point is None and bbox:
        point = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
    # The upstream evaluator prints the point on every invocation.
    with redirect_stdout(io.StringIO()):
        original = official.eval_sample_positive_gt(row, {"point": point})
    verifier["validate_expected"](row)
    parsed = verifier["parse_prediction"](raw)
    harbor = verifier["eval_sample_positive_gt"](row, {"point": parsed})
    check(point == parsed and original == harbor, f"Scorers disagree on {row['task_id']}")
    return original


def token_usage(response):
    """Read the gateway's normalized counts. Cached tokens are part of the prompt."""
    usage = response["usage"]
    values = {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    values["cached_prompt_tokens"] = usage["prompt_tokens_details"]["cached_tokens"]
    check(all(type(v) is int and v >= 0 for v in values.values())
          and values["cached_prompt_tokens"] <= values["prompt_tokens"]
          and values["total_tokens"] == values["prompt_tokens"] + values["completion_tokens"],
          "Inconsistent token counts in archived response")
    return values


def replay(archive, output):
    sys.path.insert(0, str(upstream()))
    import eval_screenspot_pro as official

    wrapper = load_wrapper()
    verifier = runpy.run_path(str(ROOT.parent / "src/screenspot_pro/task-template/tests/verify.py"))
    records = dataset("full")
    manifest = ROOT / "manifest.json"
    requests = {}
    pairs = []
    usage_runs = []
    for n in (1, 2, 3):
        protocol = archive / "harbor_parity" / f"harbor-{n}" / "protocol.json"
        check(sha(protocol.read_bytes()) == PROTOCOL_SHA, f"Unexpected archived protocol: {protocol}")
        cfg = read(protocol)
        check(cfg["manifest_sha256"] == sha(manifest.read_bytes()), "Changed parity manifest")
        old, hashes, _, _ = compare_pair("full", n, PROTOCOL_SHA, base=archive, snapshot=MODEL)
        check(not requests or hashes == requests, "Different requests across runs")
        requests = hashes
        pair = {}
        for side in SIDES:
            folder = archive / f"{side}_parity" / f"{side}-{n}" / "traces"
            judgments = {}
            tokens = Counter()
            for slug, row in records.items():
                response = read(folder / f"{slug}.json")["response"]
                tokens.update(token_usage(response))
                choice, = response["choices"]
                raw = choice["message"]["content"]
                judgments[slug] = classify(row, raw, wrapper, official, verifier)
            scores = {slug: int(value == "correct") for slug, value in judgments.items()}
            usage_runs.append({"side": side, "run": n, "requests": len(scores), **tokens})
            counts = Counter(judgments.values())
            pair[side] = {
                "side": side, "trial": n, "agent": cfg["agent"], "model": MODEL,
                "action_acc": mean(scores.values()), "wrong_format": counts["wrong_format"],
                "scores": scores, "correctness": judgments,
                "archived_action_acc": old[side]["action_acc"],
                "archived_wrong_format": old[side]["wrong_format"],
            }
            print(f"{side} {n}: {dict(counts)}")
        pairs.append(pair)

    metric, comparison = summarize(pairs)
    output.mkdir(parents=True, exist_ok=False)
    for pair in pairs:
        for side, result in pair.items():
            write(output / "score_summaries" / f"result_{side}_trial{result['trial']}.json", result)
    collect_native_results(output, archive=archive)
    write(output / "usage.json", {
        "model": MODEL, "source": "response.usage from measured traces only",
        "cached_prompt_tokens_included_in_prompt_tokens": True, "cost_usd": None, "runs": usage_runs,
    })
    write(output / "comparison.json", comparison)
    write(output / "metric.json", metric)
    print(f"Original {metric['original']}, Harbor {metric['harbor']}, MSE {comparison['per_task_mse']:.8f}")
    if not comparison["overlap"]:
        raise SystemExit("The run ranges do not overlap.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory containing original_parity/ and harbor_parity/")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for the replay results")
    args = parser.parse_args()
    replay(args.archive, args.output)
