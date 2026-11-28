"""Parenthood-disclosure classification using GPT-5.2.

Input: a CSV or ZIP containing id, Campaign story, and creator_bio.
Output: classification_reproduced.csv. Requires OPENAI_API_KEY.

"""

import csv
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

HERE = Path(__file__).resolve().parent
INPUT = HERE / "kickstarter_narrative_and_bios_classified.zip"
OUTPUT = HERE / "classification_reproduced.csv"
MODEL = "gpt-5.2"
REASONING_EFFORT = "low"
MAX_OUTPUT_TOKENS = 3500
MIN_WORDS = 50
MAX_STORY_CHARS = 20000
MAX_BIO_CHARS = 8000
MAX_QUOTE_CHARS = 320

SYSTEM_PROMPT = "You are a careful research coder. Follow definitions strictly. Never guess."
PROMPT = """Task: Detect founder parenthood disclosure.

You have:
- NARRATIVE (Campaign story)
- CREATOR_BIO

PARENTHOOD (may use narrative and/or bio)
Labels:
- father = explicit "dad/father" self-ID (or bio says father).
- mother = explicit "mom/mother" self-ID (or bio says mother).
- parent_unspecified = explicit parenthood WITHOUT mom/dad wording.

IMPORTANT CLARIFICATION:
- If the narrative/bio says "my son", "my daughter", "my kids", "our children", "our daughters/sons"
  or mentions "the birth of our child/children", then parent_unspecified MUST be YES
  (unless father/mother is explicitly stated).

Mutual exclusivity:
- If father=yes OR mother=yes, then parent_unspecified MUST be no.

Evidence rules for father/mother/parent_unspecified:
- If NO: evidence_source="" and quote fields blank.
- If YES:
  * evidence_source="narrative": provide exactly ONE quote_narrative (1–2 sentences of context); quote_bio=""
  * evidence_source="bio": provide exactly ONE quote_bio (1–2 sentences of context); quote_narrative=""
  * evidence_source="both": provide one contextual quote from each.

Do NOT infer gender from names, writing style, stereotypes, or child's gender.
Do NOT count metaphors like "this project is my baby".

Manual review:
- needs_manual_review=true only for ambiguous/contradictory cases.
- review_reason="" unless needs_manual_review=true.

Return JSON matching the schema and echo the id exactly."""

LABELS = ("father", "mother", "parent_unspecified")
SOURCES = ("", "narrative", "bio", "both")


def label_schema():
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "yes": {"type": "boolean"},
            "evidence_source": {"type": "string", "enum": list(SOURCES)},
            "quote_narrative": {"type": "string"},
            "quote_bio": {"type": "string"},
        },
        "required": ["yes", "evidence_source", "quote_narrative", "quote_bio"],
    }


ITEM_PROPERTIES = {"id": {"type": "string"}, **{name: label_schema() for name in LABELS},
                   "needs_manual_review": {"type": "boolean"}, "review_reason": {"type": "string"}}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "properties": ITEM_PROPERTIES, "required": list(ITEM_PROPERTIES),
    }}},
    "required": ["items"],
}

COLUMNS = ["id", "skipped_short_narrative", "skipped_non_english"]
for name in LABELS:
    COLUMNS.extend((f"{name}_yes", f"{name}_evidence_source",
                    f"{name}_quote_narrative", f"{name}_quote_bio"))
COLUMNS.extend(("needs_manual_review", "review_reason"))

MIN_QUOTE_CHARS = 30

EXPAND_SENTENCES_MAX = 2

_SENT_END_RE = re.compile(r"[.!?]")

CHILD_REGEXES = [
    r"\bmy\s+(?:beloved\s+|beautiful\s+|talented\s+|young\s+|little\s+)?(son|daughter|kid|child)\b",
    r"\bour\s+(?:beloved\s+|beautiful\s+|talented\s+|young\s+|little\s+)?(sons|daughters|kids|children)\b",
    r"\bthe\s+birth\s+of\s+our\s+(son|daughter|sons|daughters|child|children)\b",
    r"\bafter\s+the\s+birth\s+of\s+our\s+(son|daughter|sons|daughters|child|children)\b",
    r"\breconnected\s+after\s+the\s+birth\s+of\s+our\s+(son|daughter|sons|daughters|child|children)\b",
]

DAUGHTER_COMPANY_EXCLUDES = [
    r"\bdaughter\s+company\b",
    r"\bdaughter\s+subsidiary\b",
    r"\bdaughter\s+corporation\b",
]


def safe_str(x):
    return "" if x is None else str(x)

def compress_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def cap_text(s: str, max_chars: int) -> str:
    s = compress_ws(s)
    if len(s) > max_chars:
        return s[:max_chars] + " [TRUNCATED]"
    return s


def normalize_text(s: str) -> str:
    s = (s or "").lower()
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    s = s.replace("…", "...")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def quote_found(quote: str, text: str) -> bool:
    q = normalize_text(quote)
    t = normalize_text(text)
    return bool(q) and (q in t)


def expand_to_sentences(needle: str, source_text: str, max_sentences: int = 2, max_chars: int = 520) -> str:
    if not needle or not source_text:
        return ""

    m = re.search(re.escape(needle.strip()), source_text, flags=re.IGNORECASE)
    if not m:
        m = re.search(rf"\b{re.escape(needle.strip())}\b", source_text, flags=re.IGNORECASE)
    if not m:
        return ""

    start, end = m.start(), m.end()

    pre = source_text[:start]
    pre_ends = list(_SENT_END_RE.finditer(pre))
    sent_start = (pre_ends[-1].end() if pre_ends else 0)

    post = source_text[end:]
    post_end_match = _SENT_END_RE.search(post)
    sent_end = end + (post_end_match.end() if post_end_match else len(post))

    snippet = source_text[sent_start:sent_end].strip()

    if max_sentences > 1 and len(compress_ws(snippet)) < MIN_QUOTE_CHARS:
        post2 = source_text[sent_end:]
        post2_end_match = _SENT_END_RE.search(post2)
        sent_end2 = sent_end + (post2_end_match.end() if post2_end_match else len(post2))
        snippet = source_text[sent_start:sent_end2].strip()

    snippet = compress_ws(snippet)
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rstrip() + "…"
    return snippet


def heuristic_parent_unspecified(narrative: str, bio: str) -> Tuple[bool, str, str, str]:
    def excluded(text: str) -> bool:
        return any(re.search(pat, text or "", flags=re.IGNORECASE) for pat in DAUGHTER_COMPANY_EXCLUDES)

    def find_match(text: str) -> Optional[str]:
        if not text or excluded(text):
            return None
        for pat in CHILD_REGEXES:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                return m.group(0)
        return None

    n_match = find_match(narrative)
    b_match = find_match(bio)

    if not n_match and not b_match:
        return (False, "", "", "")

    if n_match and b_match:
        qn = expand_to_sentences(n_match, narrative, EXPAND_SENTENCES_MAX, MAX_QUOTE_CHARS)
        qb = expand_to_sentences(b_match, bio, EXPAND_SENTENCES_MAX, MAX_QUOTE_CHARS)
        return (True, "both", qn, qb)

    if n_match:
        qn = expand_to_sentences(n_match, narrative, EXPAND_SENTENCES_MAX, MAX_QUOTE_CHARS)
        return (True, "narrative", qn, "")

    qb = expand_to_sentences(b_match, bio, EXPAND_SENTENCES_MAX, MAX_QUOTE_CHARS)
    return (True, "bio", "", qb)


def normalize_parent_label_no(lbl: Dict[str, Any]) -> Dict[str, Any]:
    lbl["yes"] = False
    lbl["evidence_source"] = ""
    lbl["quote_narrative"] = ""
    lbl["quote_bio"] = ""
    return lbl


def _ensure_context_quote(q: str, src_text: str) -> str:
    q = (q or "").strip()
    if not q:
        return ""
    if len(q) < MIN_QUOTE_CHARS:
        expanded = expand_to_sentences(q, src_text, EXPAND_SENTENCES_MAX, MAX_QUOTE_CHARS)
        if expanded:
            q = expanded
    q = compress_ws(q)
    if len(q) > MAX_QUOTE_CHARS:
        q = q[:MAX_QUOTE_CHARS].rstrip() + "…"
    return q


def qc_parent(lbl_key: str, item: Dict[str, Any], narrative: str, bio: str) -> Tuple[Dict[str, Any], List[str]]:
    issues = []
    lbl = item[lbl_key]
    yes = bool(lbl.get("yes", False))

    if not yes:
        lbl["evidence_source"] = ""
        lbl["quote_narrative"] = ""
        lbl["quote_bio"] = ""
        item[lbl_key] = lbl
        return item, issues

    esrc = safe_str(lbl.get("evidence_source", ""))
    qn = safe_str(lbl.get("quote_narrative", ""))
    qb = safe_str(lbl.get("quote_bio", ""))

    if esrc not in ["narrative", "bio", "both"]:
        issues.append(f"{lbl_key}=YES but evidence_source invalid/blank.")
        item[lbl_key] = normalize_parent_label_no(lbl)
        return item, issues

    if esrc == "narrative":
        if not qn.strip() or qb.strip():
            issues.append(f"{lbl_key}=YES narrative-only requires quote_narrative and blank quote_bio.")
            item[lbl_key] = normalize_parent_label_no(lbl)
            return item, issues
        qn2 = _ensure_context_quote(qn, narrative)
        if not quote_found(qn2, narrative):
            issues.append(f"{lbl_key}=YES but quote_narrative not found in narrative.")
            item[lbl_key] = normalize_parent_label_no(lbl)
            return item, issues
        lbl["quote_narrative"] = qn2
        lbl["quote_bio"] = ""

    elif esrc == "bio":
        if not qb.strip() or qn.strip():
            issues.append(f"{lbl_key}=YES bio-only requires quote_bio and blank quote_narrative.")
            item[lbl_key] = normalize_parent_label_no(lbl)
            return item, issues
        qb2 = _ensure_context_quote(qb, bio)
        if not quote_found(qb2, bio):
            issues.append(f"{lbl_key}=YES but quote_bio not found in bio.")
            item[lbl_key] = normalize_parent_label_no(lbl)
            return item, issues
        lbl["quote_bio"] = qb2
        lbl["quote_narrative"] = ""

    else:
        if not qn.strip() or not qb.strip():
            issues.append(f"{lbl_key}=YES both requires quotes from BOTH sources.")
            item[lbl_key] = normalize_parent_label_no(lbl)
            return item, issues
        qn2 = _ensure_context_quote(qn, narrative)
        qb2 = _ensure_context_quote(qb, bio)
        if not quote_found(qn2, narrative):
            issues.append(f"{lbl_key}=YES both but narrative quote not found.")
            item[lbl_key] = normalize_parent_label_no(lbl)
            return item, issues
        if not quote_found(qb2, bio):
            issues.append(f"{lbl_key}=YES both but bio quote not found.")
            item[lbl_key] = normalize_parent_label_no(lbl)
            return item, issues
        lbl["quote_narrative"] = qn2
        lbl["quote_bio"] = qb2

    item[lbl_key] = lbl
    return item, issues


def enforce_parent_exclusivity(item: Dict[str, Any]) -> Dict[str, Any]:
    if item["father"]["yes"] or item["mother"]["yes"]:
        item["parent_unspecified"] = normalize_parent_label_no(item["parent_unspecified"])
    return item


def postprocess(item, story, bio):
    issues = []
    for name in LABELS:
        item, problems = qc_parent(name, item, story, bio)
        issues.extend(problems)
    item = enforce_parent_exclusivity(item)
    if not any(item[name]["yes"] for name in LABELS):
        yes, source, qn, qb = heuristic_parent_unspecified(story, bio)
        if yes:
            item["parent_unspecified"] = {"yes": True, "evidence_source": source,
                                         "quote_narrative": qn or "", "quote_bio": qb or ""}
    if issues:
        item["needs_manual_review"] = True
        prior = safe_str(item.get("review_reason", "")).strip()
        item["review_reason"] = (prior + " | " + "; ".join(issues)).strip(" |")
    if not item["needs_manual_review"]:
        item["review_reason"] = ""
    return item, issues


def output_record(identifier, flags=None):
    record = dict.fromkeys(COLUMNS, "")
    record["id"] = identifier
    record.update(flags or {})
    return record


def classify(client, identifier, story, bio):
    request_story = cap_text(story, MAX_STORY_CHARS)
    request_bio = cap_text(bio, MAX_BIO_CHARS)
    response = client.responses.create(
        model=MODEL,
        input=[{"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user", "content": f"{PROMPT}\n\nID: {identifier}\nNARRATIVE:\n{request_story or '[EMPTY]'}\nCREATOR_BIO:\n{request_bio or '[EMPTY]'}"}],
        reasoning={"effort": REASONING_EFFORT},
        text={"verbosity": "low", "format": {"type": "json_schema", "name": "parenthood_disclosure",
                                            "strict": True, "schema": SCHEMA}},
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )
    item = json.loads(response.output_text)["items"][0]
    if item.get("id") != identifier:
        raise ValueError("Model response ID does not match request ID")
    record = output_record(identifier)
    item, issues = postprocess(item, story, bio)
    for name in LABELS:
        for field, value in item[name].items():
            record[f"{name}_{field}"] = value
    record["needs_manual_review"] = bool(item["needs_manual_review"] or issues)
    record["review_reason"] = item["review_reason"]
    return record


def source_rows(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(names) != 1:
                raise ValueError("Expected one CSV inside the ZIP archive")
            with archive.open(names[0]) as stream:
                import io
                yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""))
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Put the classification ZIP next to this script: {INPUT}")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in your environment before running")
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    completed = set()
    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames and reader.fieldnames != COLUMNS:
                raise ValueError("Existing output has a different header")
            completed = {row["id"] for row in reader}
    client = OpenAI()
    with OUTPUT.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        if OUTPUT.stat().st_size == 0:
            writer.writeheader()
        for row in source_rows(INPUT):
            identifier = row["id"]
            if identifier in completed:
                continue
            story, bio = row.get("Campaign story", ""), row.get("creator_bio", "")
            flags = {flag: row.get(flag, "") for flag in ("skipped_short_narrative", "skipped_non_english")}
            if flags["skipped_short_narrative"].lower() == "true" or flags["skipped_non_english"].lower() == "true" or len(re.findall(r"\b\w+\b", story)) < MIN_WORDS:
                result = output_record(identifier, flags)
            else:
                try:
                    result = classify(client, identifier, story, bio)
                except Exception as exc:
                    print(f"{identifier}: {exc}")
                    continue
            result.update(flags)
            writer.writerow(result)
            stream.flush()
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
