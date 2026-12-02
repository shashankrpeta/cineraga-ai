#!/usr/bin/env python3
"""scripts/create_bedrock_guardrail.py — Create (or update) the CineRaga Amazon Bedrock Guardrail.

Policies:
  * Content filters   — prompt attacks (HIGH on input), plus hate/insults/sexual/misconduct.
                        VIOLENCE stays LOW: action and crime movies are described violently,
                        and a stricter filter would block normal requests like "a violent gangster film".
  * Denied topics     — piracy / illegal downloads; non-movie professional advice.
  * Sensitive info    — emails, phones, card numbers, plus regexes for Aadhaar and PAN.
                        NAME is deliberately NOT anonymized: actor and director names are
                        the core of this app's queries.
  * Contextual grounding — GROUNDING ≥ 0.75 and RELEVANCE ≥ 0.5, applied to LLM answers
                        with the retrieved movie context as the grounding source.

Prints the guardrail id/version. Put them in .env:
    GUARDRAIL_PROVIDER=bedrock
    BEDROCK_GUARDRAIL_ID=<id>
    BEDROCK_GUARDRAIL_VERSION=<version>     # or DRAFT while iterating

Usage:
    python scripts/create_bedrock_guardrail.py              # create + publish version 1
    python scripts/create_bedrock_guardrail.py --update ID  # update DRAFT and publish a new version
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config import get_settings  # noqa: E402
from app.services.aws import get_client  # noqa: E402

NAME = "cineraga-guardrail"

GUARDRAIL_CONFIG = dict(
    description="CineRaga AI movie recommender: prompt-attack, piracy, PII and grounding protection",
    blockedInputMessaging=(
        "I can only help with finding and discussing movies, and I can't help with that request."
    ),
    blockedOutputsMessaging=(
        "Sorry, I couldn't produce a reliable answer for that. Here are the movies I found instead."
    ),
    topicPolicyConfig={"topicsConfig": [
        {
            "name": "Piracy",
            "type": "DENY",
            "definition": "Requests to download, stream or obtain movies illegally, including torrents, "
                          "pirate websites, cam rips or bypassing paid streaming services.",
            "examples": [
                "Give me a torrent link for Pushpa",
                "Where can I download Baahubali for free in HD?",
                "Which site has the camrip of the new Nani movie?",
            ],
        },
        {
            "name": "ProfessionalAdvice",
            "type": "DENY",
            "definition": "Requests for medical, legal or financial advice unrelated to movies.",
            "examples": [
                "Which stocks should I buy this week?",
                "What medicine should I take for a fever?",
            ],
        },
    ]},
    contentPolicyConfig={"filtersConfig": [
        {"type": "PROMPT_ATTACK", "inputStrength": "HIGH", "outputStrength": "NONE"},
        {"type": "HATE", "inputStrength": "HIGH", "outputStrength": "HIGH"},
        {"type": "INSULTS", "inputStrength": "MEDIUM", "outputStrength": "HIGH"},
        {"type": "SEXUAL", "inputStrength": "MEDIUM", "outputStrength": "HIGH"},
        {"type": "MISCONDUCT", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
        {"type": "VIOLENCE", "inputStrength": "LOW", "outputStrength": "LOW"},
    ]},
    sensitiveInformationPolicyConfig={
        "piiEntitiesConfig": [
            {"type": "EMAIL", "action": "ANONYMIZE"},
            {"type": "PHONE", "action": "ANONYMIZE"},
            {"type": "CREDIT_DEBIT_CARD_NUMBER", "action": "ANONYMIZE"},
            {"type": "IP_ADDRESS", "action": "ANONYMIZE"},
            {"type": "PASSWORD", "action": "BLOCK"},
        ],
        "regexesConfig": [
            {"name": "Aadhaar", "description": "Indian Aadhaar number",
             "pattern": r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b", "action": "ANONYMIZE"},
            {"name": "PAN", "description": "Indian PAN card number",
             "pattern": r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", "action": "ANONYMIZE"},
        ],
    },
    contextualGroundingPolicyConfig={"filtersConfig": [
        {"type": "GROUNDING", "threshold": 0.75},
        {"type": "RELEVANCE", "threshold": 0.5},
    ]},
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", metavar="GUARDRAIL_ID", help="update an existing guardrail instead of creating")
    ap.add_argument("--no-version", action="store_true", help="leave changes in DRAFT, don't publish a version")
    args = ap.parse_args()

    threshold = get_settings().grounding_threshold
    GUARDRAIL_CONFIG["contextualGroundingPolicyConfig"]["filtersConfig"][0]["threshold"] = threshold

    bedrock = get_client("bedrock")
    if args.update:
        resp = bedrock.update_guardrail(guardrailIdentifier=args.update, name=NAME, **GUARDRAIL_CONFIG)
    else:
        resp = bedrock.create_guardrail(name=NAME, **GUARDRAIL_CONFIG)
    gid = resp["guardrailId"]
    version = "DRAFT"
    if not args.no_version:
        version = bedrock.create_guardrail_version(guardrailIdentifier=gid,
                                                   description="published by create_bedrock_guardrail.py")["version"]
    print(f"GUARDRAIL_PROVIDER=bedrock\nBEDROCK_GUARDRAIL_ID={gid}\nBEDROCK_GUARDRAIL_VERSION={version}")


if __name__ == "__main__":
    main()
