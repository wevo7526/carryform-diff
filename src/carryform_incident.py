"""Conservative, input-only constraints for the built-in incident extraction task."""
import re

PREFIX = r"(?:\d+[.)]\s*)?"
PRODUCTION = PREFIX + r"(?:the )?production(?: service| system)? "
POSITIVE = re.compile(PRODUCTION + r"(?:(?:has )?recovered|(?:is working|works|is online) again|is back online)(?: at (?:noon|midnight|\d{1,2}:\d{2}(?: utc)?))?\.?", re.I)
NEGATIVE = re.compile(PRODUCTION + r"(?:(?:is )?still (?:down|offline|failing|fails)|has not recovered|remains (?:offline|down))\.?", re.I)
OUTAGE = re.compile(PREFIX + r"(?:the )?([\w-]+(?: [\w-]+){0,4}) (?:failed|stalled|stopped|went down|was unavailable) (?:in|for|across) ([\w-]+(?: [\w-]+){0,4})\.?", re.I)


def recovery(lines):
    """An unambiguous production status can bind its own one-based citation."""
    matches = []
    staging = False
    for i, raw in enumerate(lines, 1):
        line = raw.strip()
        if POSITIVE.fullmatch(line):
            matches.append(("confirmed", i))
        elif NEGATIVE.fullmatch(line):
            matches.append(("denied", i))
        elif re.search(r"\b(production|live|prod|users|customers? report|back online|restored|recover\w*)\b", line, re.I):
            return None
        elif re.search(r"\b(staging|test environment)\b", line, re.I):
            staging = True
        elif line and not OUTAGE.fullmatch(line):
            return None
    if len(matches) == 1:
        return matches[0]
    if not matches and staging:
        return "unknown", None
    return None


def phrases(lines):
    facts = {}
    subjects = [(i, m) for i, line in enumerate(lines, 1) if (m := OUTAGE.fullmatch(line.strip()))]
    if len(subjects) == 1:
        i, match = subjects[0]
        if not re.search(r"\b(if|might|possibly|no|never|not|neither|either|but|and|or|reportedly|except|only)\b", match[0], re.I):
            facts["component"] = (match[1], i)
            facts["impact_scope"] = (match[2], i)
    status = recovery(lines)
    if status:
        facts["production_recovery"] = status
    return facts
