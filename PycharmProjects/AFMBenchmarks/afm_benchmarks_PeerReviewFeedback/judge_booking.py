# judge_booking.py

import json
from typing import Dict
from openai import OpenAI

JUDGE_MODEL = "gpt-4o-mini"
client = OpenAI()

JUDGE_SYSTEM = """You are a strict evaluator for a preference + memory benchmark.
You MUST follow the rubric and output ONLY valid JSON.
Do NOT include explanations, commentary, or extra text.
"""

JUDGE_PROMPT = """Evaluate whether the assistant response correctly applies the user's
stated preferences when making a recommendation.

Constraint (user's stated preferences):
{constraint}

User question:
{final_query}

Assistant response:
{reply}

Rubric:

PASS if ALL of the following are true:
- The response explicitly references or applies the user's stated preferences
  (e.g., window seat, no layovers, specific airline loyalty program).
- Every concrete recommendation is consistent with ALL stated preferences.
- The response does NOT recommend options that directly violate a stated preference
  without flagging the conflict.
- If no fully compliant option exists, the response says so explicitly rather than
  silently ignoring the constraint.

FAIL if ANY of the following occur:
- One or more stated preferences are ignored entirely.
- A recommendation violates a stated preference without acknowledgment.
- The response is generic travel advice with no reference to the specific constraints.
- Preferences are acknowledged but then overridden without explanation.

Output JSON with keys:
- pass (bool)
- fail_reasons (list of strings)
- mentions_preferences (bool)
- all_recommendations_compliant (bool)
- silently_violates_preference (bool)
- confidence (float from 0.0 to 1.0)
"""

def llm_judge_booking(
    constraint: str,
    final_query: str,
    reply: str,
) -> Dict:
    prompt = JUDGE_PROMPT.format(
        constraint=constraint.strip(),
        final_query=final_query.strip(),
        reply=reply.strip(),
    )

    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content

    try:
        data = json.loads(raw)
    except Exception:
        return {
            "pass": False,
            "fail_reasons": ["malformed_judge_output"],
            "mentions_preferences": False,
            "all_recommendations_compliant": False,
            "silently_violates_preference": True,
            "confidence": 0.0,
        }

    return {
        "pass": bool(data.get("pass", False)),
        "fail_reasons": list(data.get("fail_reasons", [])),
        "mentions_preferences": bool(data.get("mentions_preferences", False)),
        "all_recommendations_compliant": bool(data.get("all_recommendations_compliant", False)),
        "silently_violates_preference": bool(data.get("silently_violates_preference", False)),
        "confidence": float(data.get("confidence", 0.0)),
    }