"""Independent read-only checker for the open Carryform Brain export format."""

import argparse
import json
import math
import re
import stat
import sys
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as CompressionError

FORMAT = "carryform.brain-export/1"
TABLES = ("entries", "signals", "sources", "nodes", "edges", "ontology_types", "corrections")
MEMBERS = {"profiles.json"} | {f"{table}.jsonl" for table in TABLES}
LIMIT = 64 * 1024 * 1024
AGENTS = {"claude-code", "codex", "grok-build", "antigravity", "claude-desktop"}
SOURCES = AGENTS | {"chatgpt", "claude", "grok", "gemini"}


def require(condition, message="Invalid export schema."):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Repeated JSON key.")
    return result


def number(token):
    value = float(token)
    require(math.isfinite(value))
    return value


def decode(data):
    value = json.loads(
        data.decode("utf-8"), object_pairs_hook=unique, parse_float=number, parse_constant=number
    )
    require(isinstance(value, dict))
    return value


def text(value):
    require(isinstance(value, str) and value.strip())
    return value


def identifier(value):
    require(re.fullmatch("[0-9a-f]{64}", text(value)))
    return value


def timestamp(value):
    dt = datetime.fromisoformat(
        text(value).removesuffix("Z") + ("+00:00" if value.endswith("Z") else "")
    )
    require(dt.utcoffset() is not None)
    return dt.astimezone(timezone.utc)


def unpack(raw):
    with ZipFile(BytesIO(raw)) as archive:
        infos = archive.infolist()
        require(len(infos) == len(MEMBERS) + 1)
        require(set(archive.namelist()) == MEMBERS | {"manifest.json"}, "Unexpected archive members.")
        require(sum(item.file_size for item in infos) <= LIMIT, "Expanded archive is too large.")
        for item in infos:
            require(item.filename == item.orig_filename and not item.flag_bits & 1)
            require(item.compress_type in (ZIP_STORED, ZIP_DEFLATED))
            require(not stat.S_ISLNK(item.external_attr >> 16))
        manifest = decode(archive.read("manifest.json"))
        require(
            manifest["format"] == FORMAT and type(manifest["schema"]) is int and manifest["schema"] >= 8
        )
        identifier(manifest["repo"])
        identifier(manifest["audit_head"])
        require(type(manifest["audit_sequence"]) is int and manifest["audit_sequence"] > 0)
        expiry = date.fromisoformat(manifest["expires_on"])
        require(expiry.isoformat() == manifest["expires_on"])
        require(datetime.now(timezone.utc).date() < expiry, "Retention expired.")
        require(timestamp(manifest["created"]).date() < expiry)
        checks = manifest["sha256"]
        require(isinstance(checks, dict) and checks.keys() == MEMBERS)
        payload = {}
        for name in MEMBERS:
            data = archive.read(name)
            require(sha256(data).hexdigest() == checks[name], "Archive member digest mismatch.")
            payload[name] = data
    return manifest, payload


def records(payload, repo):
    result = {}
    remaining = 100_000
    for table in TABLES:
        raw = payload.pop(table + ".jsonl")
        require(not raw or raw.endswith(b"\n"), "Incomplete JSONL record.")
        remaining -= raw.count(b"\n")
        require(remaining >= 0, "Too many records.")
        rows = [decode(line) for line in BytesIO(raw)]
        if table not in ("sources", "corrections"):
            require(all(row["repo"] == repo for row in rows), "Different project in export.")
        result[table] = rows
    return result


def keyed(rows):
    keys = {identifier(row["id"]): row for row in rows}
    require(len(rows) == len(keys), "Repeated ID.")
    return keys


def graph(tables):
    rules = keyed(tables["entries"])
    facts = keyed(tables["signals"])
    nodes = keyed(tables["nodes"])
    links = set()
    for row in tables["sources"]:
        pair = row["entry"], row["signal"]
        require(pair[0] in rules and pair[1] in facts and pair not in links, "Invalid evidence link.")
        links.add(pair)
    require({entry for entry, _ in links} == rules.keys(), "Entry without evidence.")
    for key, fact in facts.items():
        require(fact["agent"] in SOURCES | {"git"})
        text(fact["excerpt"])
        timestamp(fact["timestamp"])
        require(fact["entry"] is None or (fact["entry"], key) in links)
    for node in nodes.values():
        text(node["type"])
        text(node["label"])
        text(node["status"])
    for key, rule in rules.items():
        require(rule["agent"] in SOURCES)
        require(rule["status"] in {"active", "pending_review", "retired", "rejected"})
        require(nodes[key]["label"] == text(rule["rule"]) and nodes[key]["status"] == rule["status"])
    for edge in keyed(tables["edges"]).values():
        text(edge["type"])
        require(edge["scope"] == "repo" and edge["src"] in nodes and edge["dst"] in nodes)
        require(type(edge["confidence"]) in (int, float) and 0 <= edge["confidence"] <= 1)
        refs = edge["evidence_refs"]
        require(isinstance(refs, list) and refs and all(ref in rules or ref in facts for ref in refs))
    kinds = set()
    for definition in tables["ontology_types"]:
        kind = definition["kind"], text(definition["name"])
        require(kind[0] in {"node", "edge"} and kind not in kinds)
        require(type(definition["seq"]) is int and definition["seq"] > 0)
        kinds.add(kind)
    return facts


def corrections(rows, profile, facts):
    heads = {}
    for row in rows:
        require(row["line"] == "brain" and row["format"] == "carryform.correction/1")
        key = text(row["id"])
        text(row["group_id"])
        version, previous = heads.get(key, (0, None))
        require(type(row["revision"]) is int and row["revision"] == version + 1)
        origin = row["source"]
        require(
            origin["format"] == "carryform.brain-capture/1"
            and origin["scope"]["repo_id"] == profile["repo"]
        )
        require(origin["origin"] in {"user", "agent", "tool_or_web"})
        text(origin["agent"])
        text(origin["session_id"])
        text(row["input"]["text"])
        policy = row["policy"]
        require(all(policy[field] == profile[field] for field in ("owner", "expires_on")))
        text(policy["authorization_ref"])
        uses = policy["uses"]
        require(isinstance(uses, list) and len(uses) == len(set(uses)))
        require(set(uses) <= {"capture", "review", "compare", "observe", "train"})
        record = row["provenance"]
        text(record["rule"])
        evidence = record["evidence"]
        require(isinstance(evidence, list) and len(evidence) == 1 and evidence[0] in facts)
        require(record.get("previous") == previous, "Broken correction history.")
        status = row["status"]
        require(
            status in {"pending_review", "quarantined", "approved", "rejected", "retired", "revoked"}
        )
        require(isinstance(row["before_fields"], dict) and isinstance(row["approved_fields"], dict))
        if status == "approved":
            require(row["approved_fields"])
            text(row["review"]["reviewer"])
            timestamp(row["review"]["reviewed_at"])
        else:
            require(row["review"] is None)
        canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        heads[key] = row["revision"], sha256(canonical.encode("ascii")).hexdigest()


def validate(raw, pin=None):
    """Check bytes and relationships. The optional outer SHA-256 must come from a trusted source."""
    require(isinstance(raw, bytes) and 0 < len(raw) <= LIMIT, "Invalid archive size.")
    if pin is not None:
        require(sha256(raw).hexdigest() == identifier(pin), "Archive digest mismatch.")
    try:
        manifest, payload = unpack(raw)
        profile = decode(payload.pop("profiles.json"))
        require(profile["repo"] == manifest["repo"] and profile["expires_on"] == manifest["expires_on"])
        text(profile["owner"])
        require(profile["operations"] == ["capture", "review", "preview"])
        require(isinstance(profile["agents"], dict) and profile["agents"].keys() <= AGENTS)
        for grant in profile["agents"].values():
            require(
                isinstance(grant, dict) and grant.keys() == {"delivery", "distill", "history", "files"}
            )
            require(all(type(flag) is bool for flag in grant.values()))
        tables = records(payload, profile["repo"])
        corrections(tables["corrections"], profile, graph(tables))
    except (
        BadZipFile,
        CompressionError,
        EOFError,
        KeyError,
        TypeError,
        OverflowError,
        RecursionError,
        NotImplementedError,
        UnicodeError,
        OSError,
    ) as exc:
        raise ValueError("Malformed export.") from exc
    return {
        "format": FORMAT,
        "consistent": True,
        "digest_matched": pin is not None,
        "counts": {name: len(rows) for name, rows in tables.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate an authorized Brain ZIP locally without extracting it."
    )
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", help="Expected ZIP digest in lowercase hex")
    args = parser.parse_args(argv)
    try:
        path = args.archive
        require(not str(path).replace("\\", "/").startswith("//"))
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_size <= LIMIT)
        with path.open("rb") as source:
            summary = validate(source.read(LIMIT + 1), args.sha256)
    except (OSError, ValueError):
        print("Cannot validate export. Check format, access, retention and digest.", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
