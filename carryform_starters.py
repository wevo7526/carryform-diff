"""Fictional, inspectable inputs for three bounded tool decisions."""


def choices(*values):
    return {"type": "string", "enum": list(values)}


def planning():
    fields = {
        "next_task": choices("define_format", "build_export", "verify_export", "unknown"),
        "blocked_by": choices("missing_spec", "missing_code", "none", "unknown"),
    }
    instruction = ("Plan the next step for a CSV export. Agree on the format before coding. "
                   "Once the format is approved, build the exporter. Verify a completed exporter. "
                   "Use unknown when the status is unclear.")
    examples = [
        ("The team hasn't agreed on columns.", "define_format", "missing_spec"),
        ("Column names are final. No code exists yet.", "build_export", "missing_code"),
        ("The exporter is implemented. Tests are pending.", "verify_export", "none"),
    ]
    cases = [
        ("columns", "The CSV format still needs approval.", "define_format", "missing_spec"),
        ("build", "The format is approved. Implementation has not begun.", "build_export", "missing_code"),
        ("verify", "The exporter is complete and needs testing.", "verify_export", "none"),
    ]
    return ("plan_export", instruction, fields, examples, cases,
            "The team approved the CSV format. We still need to write the exporter.")


def coding():
    fields = {
        "change": choices("use_less_equal", "use_less", "keep", "unknown"),
        "boundary_test": choices("accept_limit", "reject_limit", "unknown"),
    }
    instruction = ("Review a Python limit check against its requirement. The function returns True "
                   "when the value is allowed. Suggest a comparison change and the expected result "
                   "at the exact limit. Keep correct code. Use unknown if the rule is missing.")
    examples = [
        ("Allow at most 4 files.\ndef allowed(n): return n < 4", "use_less_equal", "accept_limit"),
        ("Allow fewer than 6 jobs.\ndef allowed(n): return n <= 6", "use_less", "reject_limit"),
        ("Allow up to 8 rows inclusive.\ndef allowed(n): return n <= 8", "keep", "accept_limit"),
    ]
    cases = [
        ("inclusive", "Allow at most 10 items.\ndef allowed(n): return n < 10", "use_less_equal", "accept_limit"),
        ("exclusive", "Allow fewer than 10 items.\ndef allowed(n): return n <= 10", "use_less", "reject_limit"),
        ("unchanged", "Allow fewer than 10 items.\ndef allowed(n): return n < 10", "keep", "reject_limit"),
    ]
    return ("review_limit", instruction, fields, examples, cases,
            "Allow at most 20 uploads.\ndef allowed(n): return n < 20")


def strategy():
    fields = {
        "decision": choices("pause", "pilot", "expand", "unknown"),
        "reason": choices("no_demand", "unproven_retention", "repeat_use", "unknown"),
    }
    instruction = ("Recommend a rollout step. Pause if customers declined the offer. "
                   "Run a pilot if customers expressed interest without repeat use. "
                   "Expand only with evidence of repeat use. Use unknown when there is no evidence.")
    examples = [
        ("All prospects declined the trial.", "pause", "no_demand"),
        ("Two teams want a trial but have never used the product.", "pilot", "unproven_retention"),
        ("Existing customers use the product every week.", "expand", "repeat_use"),
    ]
    cases = [
        ("declined", "The prospects all turned down our offer.", "pause", "no_demand"),
        ("interest", "Five teams requested access. Nobody has tried it yet.", "pilot", "unproven_retention"),
        ("retained", "All three pilot teams returned every week for two months.", "expand", "repeat_use"),
    ]
    return ("review_rollout", instruction, fields, examples, cases,
            "Four teams asked to try the export feature. None has used it yet.")


STARTERS = {"planning": planning, "coding": coding, "strategy": strategy}


def starter(name):
    action, system, fields, demonstrations, cases, new_text = STARTERS[name]()
    tool = {"name": action, "input_schema": {
        "type": "object", "properties": fields, "required": list(fields), "additionalProperties": False,
    }}
    examples = [{"text": text, "approved": dict(zip(fields, answers, strict=True))}
                for text, *answers in demonstrations]
    reviews = []
    for uid, text, *answers in cases:
        approved = dict(zip(fields, answers, strict=True))
        # One intentional baseline error shows why a review outranks a recorded call.
        recorded = dict(approved)
        if not reviews:
            recorded[next(iter(fields))] = "unknown"
        reviews.append((uid, text, approved, recorded))
    return system, tool, examples, reviews, new_text
