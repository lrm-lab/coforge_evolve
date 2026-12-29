"""Explicit, local-only inputs for an owner's ops loop. No recursive export scans."""
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from .domains import Case, digest, require, slug, validate


_CASES = ("dev", "transfer", "train")
_SECRET = re.compile(
    r"\bmars_[a-zA-Z0-9_-]{43}|-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer\s+[\w.+/=-]{8,}|"
    r"\b(?:sk-|ghp_|github_pat_|hf_|sfp_)[\w-]{12,}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|"
    r"""\b[a-z][\w+.-]*://[^/\s"'?#@]+@|"""
    r"(?:\b|_)(?:api[_-]?key|password|access[_-]?token|authorization|coforge_agent_context|"
    r"""aws_secret_access_key|aws_session_token|client_secret)["']?\s*[:=]\s*["']?[^\s"']+""",
    re.I,
)
_CONTROL = re.compile(r"<\|[^\r\n|]{1,80}\|>|</?(?:tool_call|tool_response|think|s)>|"
                      r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x85\u2028\u2029\ud800-\udfff]", re.I)


def require_clean(value):
    """Catch common credential patterns. Upstream redaction is still required."""
    def inspect(item):
        if isinstance(item, str):
            require(not _SECRET.search(item), "possible secret in input")
            require(not _CONTROL.search(item), "control token in input")
        elif isinstance(item, dict):
            for key, child in item.items():
                inspect(key)
                inspect(child)
        elif isinstance(item, list):
            for child in item:
                inspect(child)

    # The JSON form catches credential fields. Inspect original strings too, since
    # serializing embedded JSON or log lines escapes their quotes and line breaks.
    inspect(json.dumps(value, ensure_ascii=False, allow_nan=False))
    inspect(value)


def protected_inputs(cases):
    signatures = set()
    for case in cases:
        signatures.update((case.inputs_digest,
                           digest({f"/app/inputs/{k}.json": v for k, v in case.inputs.items()})))
        signatures.update(digest(v) for v in case.inputs.values() if isinstance(v, (dict, list)) and v)
    return signatures


def check_observations(text, protected):
    """Detect copied input files in prose, nested objects and JSON-encoded strings."""
    decoder = json.JSONDecoder()
    queue = [text]
    while queue:
        node = queue.pop()
        if isinstance(node, (dict, list)):
            require(digest(node) not in protected, "evaluation inputs or answers in development material")
            queue.extend(node.values() if isinstance(node, dict) else node)
        elif isinstance(node, str):
            end = 0
            for match in re.finditer(r"[\[{]", node):
                if match.start() < end:
                    continue
                try:
                    data, end = decoder.raw_decode(node, match.start())
                except json.JSONDecodeError:
                    continue
                queue.append(data)


def check_notes(data, notes):
    """Apply the split boundary before feedback reaches a teacher or a task."""
    if not notes:
        return
    cases = data["dev"] + data["transfer"]
    prompts = {" ".join(c.instruction.split()) for c in cases}
    protected = protected_inputs(cases) | {digest(c.expected) for c in cases}
    for note in notes:
        require(" ".join(note["text"].split()) not in prompts, "evaluation prompt in memory")
        check_observations(note["text"], protected)


def _json(text):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON field")
        return obj

    def invalid(_):
        raise ValueError("non-finite number")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def _read(folder, name):
    require(isinstance(name, str) and name and "\\" not in name
            and all(p not in ("", ".", "..") for p in name.split("/")), "unsafe input path")
    path = folder
    for part in name.split("/"):
        path /= part
        require(not path.is_symlink(), "symlink in source path")
    require(path.is_file() and path.resolve().is_relative_to(folder), "invalid source file")
    data = path.read_bytes()
    return data.decode("utf-8-sig"), hashlib.sha256(data).hexdigest()


def _nonempty(x):
    require(isinstance(x, str) and any(c.isprintable() and not c.isspace() for c in x)
            and "\x00" not in x, "expected non-empty text")
    return x


def _metadata(src):
    require(isinstance(src, dict) and src.keys() <= {
        "id", "path", "kind", "origin", "approved", "license", "url", "sha256", "cell", "format"
    }, "unexpected source fields")
    slug(src.get("id"))
    require(src.get("approved") is True, "source not reviewed for this purpose")
    require(src.get("kind") in (*_CASES, "notes", "examples"), "unknown or forbidden input split")
    require(src.get("origin") in ("coforge", "synthetic", "public"), "invalid source origin")
    if src["origin"] == "public":
        require(src["kind"] != "notes", "public data cannot become personal notes")
        _nonempty(src.get("license"))
        url = urlsplit(_nonempty(src.get("url")))
        require(url.scheme == "https" and url.hostname and not url.username
                and not url.password and not url.query and not url.fragment, "use a public source URL")
    else:
        require(not ({"license", "url"} & src.keys()), "unexpected private metadata")
    if "cell" in src:
        slug(src["cell"])
    if "format" in src:
        require(src["kind"] == "examples" and src["origin"] == "public"
                and src["format"] == "kubeintellect", "unsupported source format")


def _rows(src, text):
    suffix = Path(src["path"]).suffix.lower()
    if suffix == ".md" and src["kind"] == "notes":
        return [{"text": text}]
    if suffix == ".jsonl":
        return [_json(line) for line in text.splitlines() if line.strip()]
    require(suffix == ".json", "expected JSON, JSONL or a Markdown note")
    items = _json(text)
    require(isinstance(items, list), "expected JSON array")
    return items


def _messages(row, fmt):
    if fmt == "kubeintellect":
        require(row.get("synthetic") is True and isinstance(row.get("evidence"), list)
                and row["evidence"], "expected a synthetic KubeIntellect incident")
        # Keep only read-only observations. Never import the proposed remediation.
        observations = [{k: _nonempty(item.get(k)) for k in ("tool", "query", "output")}
                        for item in row["evidence"] if isinstance(item, dict)]
        require(len(observations) == len(row["evidence"]), "invalid evidence")
        prompt = _nonempty(row.get("question")) + "\n" + json.dumps(observations, ensure_ascii=False)
        answer = row.get("root_cause")
    elif set(row) == {"messages"}:
        pair = row["messages"]
        require(isinstance(pair, list) and len(pair) == 2 and all(
            isinstance(m, dict) and set(m) == {"role", "content"} and m["role"] == role
            for m, role in zip(pair, ("user", "assistant"))
        ), "expected a user/assistant pair")
        prompt, answer = [m["content"] for m in pair]
    else:
        require(set(row) <= {"instruction", "input", "output"}, "unexpected example fields")
        prompt, answer = _nonempty(row.get("instruction")), row.get("output")
        if row.get("input") != "" and "input" in row:
            prompt += "\n" + _nonempty(row["input"])
    return [{"role": "user", "content": _nonempty(prompt)},
            {"role": "assistant", "content": _nonempty(answer)}]


def load_sources(folder: Path, owner: str) -> dict:
    """Validate all declared files before handing material to the workflow."""
    folder = Path(folder).resolve(strict=True)
    raw, _ = _read(folder, "sources.json")
    manifest = _json(raw)
    require(isinstance(manifest, dict) and set(manifest) == {"owner", "sources"}
            and manifest["owner"] == slug(owner), "manifest scope mismatch")
    require(isinstance(manifest["sources"], list), "expected source list")
    result = {k: [] for k in (*_CASES, "notes", "examples", "sources")}
    ids, hashes, prompts = set(), set(), set()
    partitions = {}

    def bind(identity, split):
        require(partitions.setdefault(identity, split) == split, "overlap across data splits")

    for src in manifest["sources"]:
        require_clean(src)
        _metadata(src)
        kind, source_id = src["kind"], src["id"]
        split = kind if kind in _CASES else "train"
        text, sha = _read(folder, src.get("path"))
        require(src.get("sha256", sha) == sha, "changed input file")
        require(source_id not in ids and sha not in hashes, "duplicate source ID or file")
        ids.add(source_id)
        hashes.add(sha)
        rows = _rows(src, text)
        require(rows, "empty source")
        result["sources"].append(dict(src, sha256=sha, count=len(rows)))
        for row in rows:
            require(isinstance(row, dict), "expected row object")
            require_clean(row)
            require(row.pop("owner", owner) == owner, "record scope mismatch")
            if "event_id" in row:
                bind(("event", _nonempty(row.pop("event_id"))), split)
            cell = slug(row.pop("cell", src.get("cell")))
            require(cell == src.get("cell", cell), "cell mismatch")
            if kind in _CASES:
                fields = {"family", "instruction", "inputs", "expected"}
                require(fields <= row.keys() <= fields | {"tags"}, "invalid case fields")
                _nonempty(row["instruction"])
                case = Case(cell=cell, **row)
                bind(("event", slug(case.family)), split)
                bind(("inputs", case.inputs_digest), split)
                result[kind].append(case)
            elif kind == "notes":
                require(set(row) == {"text"}, "unexpected note fields")
                note = _nonempty(row["text"])
                require(len(note) <= 4096, "expected a short reviewed experience")
                result[kind].append(dict(cell=cell, text=note, source_id=source_id))
            else:
                if src.get("format") == "kubeintellect":
                    bind(("event", _nonempty(row.get("id"))), split)
                messages = _messages(row, src.get("format"))
                prompt = digest(" ".join(messages[0]["content"].split()))
                require(prompt not in prompts, "duplicate training prompt")
                prompts.add(prompt)
                result[kind].append(dict(cell=cell, messages=messages, source_id=source_id))
    validate(result["dev"])
    for kind in ("transfer", "train"):
        if result[kind]:
            validate(result[kind])
    check_notes(result, result["notes"])
    return result
