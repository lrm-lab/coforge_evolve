"""Bounded Polar diagnosis client. Network access requires --execute or --poll-only."""

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import time
from urllib import parse, request

from .domains import digest
from .evidence import receipt_protocol
from .pack import persist_once


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _ids(tokens):
    return isinstance(tokens, list) and tokens and all(type(x) is int and x >= 0 for x in tokens)


def _prob(x):
    return type(x) in (float, int) and -1e30 < x <= 0


def validate_online_trajectory(trajectory, *, policy, evidence):
    """Cross-check against independently captured engine spans. Return trainable token count."""
    _check(isinstance(policy, str) and policy.strip(), "missing expected policy")
    _check(isinstance(trajectory, dict) and trajectory.get("status") == "COMPLETED"
           and not trajectory.get("error"), "incomplete trajectory")
    _check(isinstance(evidence, dict) and evidence.get("source") == "engine",
           "independent engine evidence required")
    traces, originals = trajectory.get("traces"), evidence.get("traces")
    _check(isinstance(traces, list) and traces and isinstance(originals, list)
           and len(traces) == len(originals), "trace count mismatch")
    total = 0
    for trace, raw in zip(traces, originals):
        _check(isinstance(trace, dict) and isinstance(raw, dict), "bad trace")
        _check(_ids(trace.get("prompt_ids")) and _ids(raw.get("prompt_ids"))
               and trace["prompt_ids"] == raw["prompt_ids"], "bad prompt")
        ids, mask, lp = (trace.get(k) for k in ("response_ids", "loss_mask", "response_logprobs"))
        _check(_ids(ids) and isinstance(mask, list) and isinstance(lp, list)
               and len(ids) == len(mask) == len(lp) and all(_prob(p) for p in lp)
               and all(type(m) is int and m in (0, 1) for m in mask) and any(mask),
               "bad token alignment, mask or logprobs")
        engine = trace.get("engine_data", {})
        _check(isinstance(engine, dict), "bad engine_data")
        versions = engine.get("completions", [])
        _check(isinstance(versions, list) and all(
            isinstance(x, dict) and all(str(x[k]) == policy for k in ("weight_version", "policy_version")
                                        if k in x) for x in [engine, *versions]), "mixed engine versions")
        start = 0
        _check(isinstance(raw.get("spans"), list), "missing spans")
        for span in raw["spans"]:
            _check(isinstance(span, dict) and _ids(span.get("ids")), "invalid span")
            end = start + len(span["ids"])
            _check(ids[start:end] == span["ids"], "token mismatch")
            if span.get("kind") == "sampled":
                logs = span.get("logprobs")
                _check(span.get("policy") == policy, "policy mismatch")
                _check(all(mask[start:end]) and isinstance(logs, list)
                       and all(_prob(p) for p in logs) and logs == lp[start:end]
                       and any(p < 0 for p in logs), "missing or unverified action logprobs")
                total += end - start
            else:
                _check(span.get("kind") == "context" and not any(mask[start:end]),
                       "unknown or trainable context span")
            start = end
        _check(start == len(ids), "incomplete evidence")
    return total


def _encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _request(url, data=None, timeout=30):
    req = request.Request(url, _encode(data) if data is not None else None,
                          {"Content-Type": "application/json"})
    with request.build_opener(_NoRedirect).open(req, timeout=timeout) as response:
        return json.load(response)


def _render(args, path):
    t = json.loads(path.read_text(encoding="utf-8"))
    key = path.stem
    _check(re.fullmatch(r"[A-Za-z0-9_-]+", key) and t["task_id"] == "REPLACE_RUN_ID-" + key,
           "inconsistent template id")
    _check(type(t["num_samples"]) is int and t["num_samples"] > 0, "invalid num_samples")
    _check(t["agent"]["harness"] == "pi" and t["runtime"]["backend"] == "docker"
           and t["evaluator"]["strategy"] == "harbor" and t["evaluator"]["refresh_runtime"] is False
           and t["result_delivery"] == "inline" and not t.get("callback_url"), "unsupported template")
    if not args.execute:
        return t
    _check(args.proxy_only_confirmed, "configure a restricted network and pass --proxy-only-confirmed")
    _check(args.network and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.network)
           and args.network not in {"none", "host", "bridge", "default"}, "need a dedicated network")
    _check(args.image and re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", args.image), "pin image by digest")
    _check(args.model and args.model.strip() and args.policy and args.policy.strip(), "need --model and --policy")
    root = PurePosixPath(args.gateway_root or "")
    _check(root.is_absolute() and ".." not in root.parts, "need absolute --gateway-root")
    t["task_id"] = args.run_id + "-" + key
    t["metadata"].update(group_id=t["task_id"], policy_version=args.policy)
    t["agent"]["model_name"] = "openai/" + args.model
    # Polar Docker forces --network none when allow_internet is false. Egress controls
    # MUST be enforced by the operator's restricted Docker network.
    t["runtime"].update(image=args.image, network=args.network, allow_internet=True,
                        prepare=[dict(type="upload_dir", source=str(root / "public" / key / "inputs"),
                                      target="/app/inputs")])
    t["evaluator"]["config"]["tests_dir"] = str(root / "control" / "tests" / key)
    _check(b"REPLACE_" not in _encode(t), "unresolved placeholder")
    return t


def _protocol(item):
    """Compare submitted settings across runs without host paths, model names or credentials."""
    agent, metadata, evaluator = item["agent"], item["metadata"], item["evaluator"]
    return dict(
        task=metadata.get("task_sha256"), phase=metadata.get("phase"), instruction=item.get("instruction"),
        samples=item["num_samples"], timeout=item.get("timeout_seconds"), harness=agent["harness"],
        builder=item.get("builder", {}).get("strategy"), workdir=item["runtime"].get("workdir"),
        evaluator=evaluator["strategy"], refresh_runtime=evaluator["refresh_runtime"],
        verifier_timeout=evaluator["config"].get("verifier_timeout"),
        settings=receipt_protocol(item, metadata, agent, agent.get("config") or {}))


def _settings_digest(items):
    # Keep task identity in rendered_sha256. Cross-pack comparisons need settings only.
    settings = [{k: v for k, v in _protocol(item).items() if k not in {"task", "instruction"}}
                for item in items]
    fingerprints = {digest(s) for s in settings}
    _check(len(fingerprints) == 1, "mixed Polar evaluation settings")
    return fingerprints.pop()


def _collect(args, folder, item, task_id):
    marker, output = folder / (task_id + ".intent.json"), folder / (task_id + ".result.json")
    intent = dict(task_id=task_id, url=args.url, num_samples=item["num_samples"],
                  sha256=hashlib.sha256(_encode(item)).hexdigest())
    if args.execute and persist_once(marker, intent):
        ack = _request(args.url + "/rollout/task/submit", item)
        _check(ack.get("task_id") == task_id, "unexpected submit acknowledgement")
    else:
        if not marker.is_file():
            return "not_submitted"
        prior = json.loads(marker.read_text(encoding="utf-8"))
        _check(prior["task_id"] == task_id and prior["url"] == args.url
               and prior["num_samples"] == item["num_samples"]
               and (not args.execute or prior == intent), "changed request under existing id")
    if not output.exists():
        deadline = time.monotonic() + args.wait_seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"{task_id}: local wait expired, resume with --poll-only")
            state = _request(args.url + "/rollout/task/" + task_id, timeout=min(30, left))
            _check(state.get("task_id") == task_id, "response task id mismatch")
            if state.get("status") in ("completed", "failed"):
                persist_once(output, dict(gate="UNVERIFIED", task=state))
                break
            _check(state.get("status") == "running", "unknown task state")
            time.sleep(min(2, left))
    state = json.loads(output.read_text(encoding="utf-8"))["task"]
    rows = state.get("results", [])
    _check(state["task_id"] == task_id and state["status"] == "completed"
           and len(rows) == item["num_samples"] and len({r["session_id"] for r in rows}) == len(rows)
           and all(r["task_id"] == task_id and r["session_id"] and r["status"] == "COMPLETED"
                   and not r.get("error") for r in rows), f"{task_id}: inspect incomplete/failed sessions")
    return "UNVERIFIED"


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_dir", type=Path)
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--execute", action="store_true", help="submit and poll")
    flags.add_argument("--poll-only", action="store_true", help="only GET existing intents")
    for name in ("url", "run-id", "model", "policy", "image", "gateway-root", "network"):
        cli.add_argument("--" + name)
    cli.add_argument("--proxy-only-confirmed", action="store_true")
    cli.add_argument("--max-tasks", type=int, default=1)
    cli.add_argument("--max-sessions", type=int, default=4)
    cli.add_argument("--wait-seconds", type=float, default=600)
    args = cli.parse_args(argv)
    try:
        control = args.run_dir / "control"
        _check(args.max_tasks > 0 and args.max_sessions > 0 and 0 < args.wait_seconds < math.inf,
               "limits must be positive and finite")
        paths = sorted((control / "polar_templates").glob("*.json"))[:args.max_tasks]
        _check(paths, "no task templates")
        items = [_render(args, p) for p in paths]
        count = sum(t["num_samples"] for t in items)
        _check(count <= args.max_sessions, "session cap exceeded, lower --max-tasks")
        live = args.execute or args.poll_only
        print(json.dumps(dict(mode="submit" if args.execute else "poll" if live else "plan",
                              tasks=len(items), sessions=count, keys=[p.stem for p in paths])))
        if not live:
            return 0
        _check(args.run_id and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", args.run_id), "need safe --run-id")
        args.url = (args.url or "").rstrip("/")
        u = parse.urlsplit(args.url)
        _check(u.scheme in ("http", "https") and u.hostname and not u.username and not u.password
               and not u.query and not u.fragment, "need --url without credentials or query")
        if args.execute and (args.run_dir / "project.json").is_file():
            from .workflow import load_plan
            spec, _ = load_plan(args.run_dir)
            _check(count <= spec["session_cap"], "project budget exceeded")
            # Reserve the selected backend once. Replays may only reuse that batch.
            lock = control / "screen.intent.json"
            reservation = dict(backend="polar", batch=args.run_id, digest=spec["plan_digest"])
            persist_once(lock, reservation)
            _check(json.loads(lock.read_text()) == reservation, "this project already reserved a batch")
        folder = control / "polar" / args.run_id
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        batch = dict(url=args.url, keys=[p.stem for p in paths], sessions=count)
        index = folder / "batch.json"
        if args.execute:
            batch["rendered_sha256"] = digest([_protocol(item) for item in items])
            if (control / "ops.json").exists():
                batch["settings_sha256"] = _settings_digest(items)
            persist_once(index, batch)
        saved = json.loads(index.read_text(encoding="utf-8"))
        if args.poll_only:  # Polling does not render requests, including for pre-fingerprint batches.
            saved.pop("rendered_sha256", None)
            saved.pop("settings_sha256", None)
        _check(saved == batch, "use the original URL, task selection and runtime for this run")
        for path, item in zip(paths, items):
            task_id = args.run_id + "-" + path.stem
            print(task_id, _collect(args, folder, item, task_id), flush=True)
        return 0
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        print(f"Polar stopped: {exc}. Check saved intents before further action.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
