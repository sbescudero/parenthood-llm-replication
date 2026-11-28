"""
Prompt and model sensitivity analysis of entrepreneur parenthood disclosure.

"""

import argparse
import csv
import json
import os
import time
import zipfile
from pathlib import Path

from openai import OpenAI

from classification import (REASONING_EFFORT, MAX_OUTPUT_TOKENS,
                            MAX_STORY_CHARS, MAX_BIO_CHARS, SCHEMA, LABELS, cap_text, postprocess)

MODELS = {"mini": "gpt-5-mini", "advanced": "gpt-5.2"}
RETRY_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 10
PAUSE_BETWEEN_REQUESTS_SECONDS = 0.5

SYSTEM_ROLE = 'You are a careful research coder. Follow definitions strictly. Never guess.'
SYSTEM_NEUTRAL = 'Classify the text using the definitions provided. Do not guess.'

DEFINITIONS = """Task: Detect founder parenthood disclosure.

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

ROLE_PROMPT = DEFINITIONS

FEWSHOT_PROMPT = """Task: Classify founder parenthood disclosure.
Use the following labeled, hypothetical examples as demonstrations.

Example 1
NARRATIVE: 'I am a mother of two, and I designed this puzzle after work.'
CREATOR_BIO: ''
Correct classification: mother=yes, father=no, parent_unspecified=no.
Evidence: 'I am a mother of two, and I designed this puzzle after work.' (narrative).

Example 2
NARRATIVE: ''
CREATOR_BIO: 'I'm a dad to three wonderful kids and a photographer.'
Correct classification: father=yes, mother=no, parent_unspecified=no.
Evidence: "I'm a dad to three wonderful kids and a photographer." (bio).

Example 3
NARRATIVE: 'Our daughter inspired us to make this project.'
CREATOR_BIO: ''
Correct classification: parent_unspecified=yes, mother=no, father=no.
Evidence: 'Our daughter inspired us to make this project.' (narrative).

Example 4
NARRATIVE: 'This toy helps parents teach their children to read.'
CREATOR_BIO: 'I am a toy designer.'
Correct classification: mother=no, father=no, parent_unspecified=no.
No parenthood evidence: references to customers, not the creator's children.

Now apply the SAME general coding definitions below to the actual campaign.
""" + DEFINITIONS

COT_PROMPT = """Task: Classify founder parenthood disclosure.
Apply the common rules below, using this explicit decision sequence internally:
(1) Identify who is being described (creator vs. customers/third parties).
(2) Locate an explicit statement about the creator's own parental identity
    or own child, if one exists.
(3) Check whether that statement names mother or father. If neither, assess
    whether it clearly indicates the creator's own parenthood.
(4) Exclude metaphors, hypothetical claims, product targeting, and ambiguity.
(5) Return the final labels and verbatim evidence, without an explanation of
    your internal reasoning steps.

Apply the following SAME construct definitions:
""" + DEFINITIONS

PROMPTS = {"role": ROLE_PROMPT, "fewshot": FEWSHOT_PROMPT, "cot": COT_PROMPT}

CONDITIONS = {
    "role_advanced": ("role", "advanced"),
    "role_mini": ("role", "mini"),
    "fewshot_mini": ("fewshot", "mini"),
    "fewshot_advanced": ("fewshot", "advanced"),
    "cot_mini": ("cot", "mini"),
    "cot_advanced": ("cot", "advanced"),
}

FIELDNAMES = ["id", "condition"]
for label in LABELS:
    FIELDNAMES.extend((f"{label}_yes", f"{label}_evidence_source",
                       f"{label}_quote_narrative", f"{label}_quote_bio"))
FIELDNAMES.extend(("needs_manual_review", "review_reason"))


def load_sample(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "id" not in rows[0]:
        raise ValueError("Validation file must contain a nonempty id column")
    ids = [row["id"].strip() for row in rows]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Validation IDs must be nonempty and unique")
    return ids


def load_campaigns(path, ids):
    required = {"id", "Campaign story", "creator_bio"}
    selected = {}

    def collect(handle):
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Classification data must contain {sorted(required)}")
        for row in reader:
            study_id = row["id"].strip()
            if study_id in ids:
                if study_id in selected:
                    raise ValueError(f"Duplicate campaign ID: {study_id}")
                selected[study_id] = row

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError("Dataset ZIP must contain exactly one CSV")
            import io
            with archive.open(members[0]) as raw:
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as handle:
                    collect(handle)
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            collect(handle)

    missing = ids - selected.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} sampled IDs (e.g., {sorted(missing)[0]})")
    return selected


def validate_and_flatten(study_id, obj, narrative, bio):
    if obj.get("id") != study_id:
        raise ValueError("Model returned a mismatched study ID")
    obj, _ = postprocess(obj, narrative, bio)
    result = {f"{label}_{field}": value for label in LABELS
              for field, value in obj[label].items()}
    result["needs_manual_review"] = obj["needs_manual_review"]
    result["review_reason"] = obj["review_reason"]
    return result


def completed_pairs(path):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDNAMES:
            raise ValueError("Existing output has a different header; use a new output file")
        return {(row["id"], row["condition"]) for row in reader
                if all(row.get(f"{label}_yes") in ("True", "False") for label in LABELS)}


def append_result(path, result):
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(result)
        handle.flush()
        os.fsync(handle.fileno())


def classify(client, study_id, campaign, condition):
    prompt_type, model_type = CONDITIONS[condition]
    model = MODELS[model_type]
    narrative = cap_text(campaign["Campaign story"], MAX_STORY_CHARS)
    bio = cap_text(campaign["creator_bio"], MAX_BIO_CHARS)
    system_message = SYSTEM_ROLE if prompt_type == "role" else SYSTEM_NEUTRAL
    user_message = (PROMPTS[prompt_type] + "\n\nID: " + study_id
                    + "\nNARRATIVE:\n" + (narrative or "[EMPTY]")
                    + "\nCREATOR_BIO:\n" + (bio or "[EMPTY]"))
    response = client.responses.create(
        model=model,
        input=[{"role": "system", "content": system_message},
               {"role": "user", "content": user_message}],
        reasoning={"effort": REASONING_EFFORT},
        text={"verbosity": "low", "format": {
            "type": "json_schema", "name": "parenthood_disclosure",
            "strict": True, "schema": SCHEMA}},
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )
    if not response.output_text:
        raise ValueError(f"No JSON output; response status={response.status}")
    result = validate_and_flatten(study_id, json.loads(response.output_text)["items"][0], campaign["Campaign story"], campaign["creator_bio"])
    result.update({"id": study_id, "condition": condition})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("kickstarter_narrative_and_bios_classified.zip"))
    parser.add_argument("--validation", type=Path, default=Path("validation_200.csv"))
    parser.add_argument("--output", type=Path, default=Path("sensitivity_results_new.csv"))
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set the OPENAI_API_KEY environment variable")
    ids = load_sample(args.validation)
    campaigns = load_campaigns(args.data, set(ids))
    completed = completed_pairs(args.output)
    client = OpenAI()
    for condition in args.conditions:
        for index, study_id in enumerate(ids, start=1):
            if (study_id, condition) in completed:
                continue
            for attempt in range(1, RETRY_ATTEMPTS + 1):
                try:
                    result = classify(client, study_id, campaigns[study_id], condition)
                    append_result(args.output, result)
                    completed.add((study_id, condition))
                    print(f"{condition}: {index}/{len(ids)} complete")
                    break
                except Exception as exc:
                    if attempt == RETRY_ATTEMPTS:
                        print(f"{condition}, {study_id}: {type(exc).__name__}: {exc}")
                    else:
                        time.sleep(RETRY_DELAY_SECONDS * attempt)
            time.sleep(PAUSE_BETWEEN_REQUESTS_SECONDS)


if __name__ == "__main__":
    main()
