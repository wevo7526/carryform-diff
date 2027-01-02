# Validate a Carryform Brain export

Use an authorized, unexpired plaintext export on a trusted machine. Protect the ZIP as private data. If the sender provided an encrypted archive, decrypt it separately and use the digest for the plaintext ZIP. A hash of the encrypted file covers different bytes.

The command works after installing this checkout. You can also run the standalone file with Python 3.10 or later.

```sh
carryform-brain-validate archive.zip --sha256 <trusted-lowercase-sha256>
python src/carryform_brain_export.py archive.zip
```

Exit code 0 means the structural checks passed. An invalid or inaccessible export returns 1. The JSON result contains table counts and a `digest_matched` flag. With no external digest this flag is false. A sender who changes the archive can also change its manifest. Check an independently obtained digest to verify the exact bytes.

## Archive layout

A `carryform.brain-export/1` ZIP contains nine root files. Stored and deflated members are supported. The compressed and expanded sizes each have a 64 MiB limit. The seven tables can contain up to 100,000 rows in total. Tables contain UTF-8 JSON objects terminated by newlines.

| Member | Required relationship |
| --- | --- |
| manifest.json | Format, schema version, project digest, timestamp, expiry, audit sequence, audit head and member SHA-256 digests |
| profiles.json | Same project and expiry, owner, operations and per-agent Boolean grants |
| entries.jsonl | Each rule matches a node by ID, text and status |
| signals.jsonl | Each observation has a source, timestamp and excerpt |
| sources.jsonl | Unique entry and signal pairs cover every rule |
| nodes.jsonl | Project-scoped identities, types, labels and statuses |
| edges.jsonl | Existing endpoints, project scope, confidence in [0, 1] and evidence references |
| ontology_types.jsonl | Unique node or edge vocabulary extensions |
| corrections.jsonl | Ordered revisions with evidence, policy, review status and a digest of the previous revision |

No files are extracted. The validator checks internal relationships without loading a model, opening a Brain store or contacting a service. It cannot authenticate the original journal, screen for secrets or establish permission to share or train on the data. Keep archives out of issue reports.
