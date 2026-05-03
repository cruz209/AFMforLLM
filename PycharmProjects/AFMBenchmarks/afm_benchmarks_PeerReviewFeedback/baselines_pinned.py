# baselines_pinned.py
#
# Pinned-constraints baseline: always include the first N tokens of the
# conversation (where the constraint lives), fill remaining budget with
# the most recent turns. No compression, no retrieval.

import os
import time
import csv
from typing import List, Tuple, Dict, Optional

from openai import OpenAI
from token_counter import TokenCounter

MODEL = "gpt-4o-mini"
SYSTEM_PROMPT = "You are a helpful assistant."

# How many tokens to always pin from the start of history.
# Set to cover system + constraint message comfortably.
PIN_TOKENS = 120

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
tc = TokenCounter(MODEL)


# ============================================================
# Pinned packing
# ============================================================

def pinned_pack(
    history: List[Tuple[str, str]],
    final_query: str,
    budget: int,
    pin_tokens: int = PIN_TOKENS,
) -> Tuple[List[Dict], int]:
    """
    Always include the first pin_tokens worth of messages (the constraint region).
    Fill remaining budget from the most recent turns, walking backward.
    """
    pinned: List[Dict] = []
    pinned_used = 0

    # Phase 1: greedily pin from the start until pin_tokens exhausted
    for role, content in history:
        t = tc.count(content)
        if pinned_used + t <= pin_tokens:
            pinned.append({"role": role, "content": content})
            pinned_used += t
        else:
            break

    pinned_ids = set(id(m) for m in pinned)

    # Phase 2: fill remaining budget from newest turns, walking backward
    remaining = budget - pinned_used
    recency_msgs: List[Dict] = []
    recency_used = 0

    history_dicts = [{"role": r, "content": c} for r, c in history]
    for msg in reversed(history_dicts):
        if id(msg) in pinned_ids:
            continue
        t = tc.count(msg["content"])
        if recency_used + t <= remaining:
            recency_msgs.append(msg)
            recency_used += t
        else:
            break

    recency_msgs.reverse()
    packed = pinned + recency_msgs
    used = pinned_used + recency_used

    return packed, used


# ============================================================
# Single-seed runner
# ============================================================

def run_pinned_live(
    history: List[Tuple[str, str]],
    final_query: str,
    budget: int,
    judge_fn,
    judge_constraint: str,
    pin_tokens: int = PIN_TOKENS,
) -> Dict:
    packed, used_tokens = pinned_pack(history, final_query, budget, pin_tokens)
    messages = packed + [{"role": "user", "content": final_query}]

    t0 = time.time()
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.0,
    )
    latency = time.time() - t0

    reply = response.choices[0].message.content.strip()
    judge_result = judge_fn(
        constraint=judge_constraint,
        final_query=final_query,
        reply=reply,
    )

    return {
        "reply": reply,
        "pass": int(judge_result["pass"]),
        "used_tokens": used_tokens,
        "latency_s": latency,
        "judge": judge_result,
        "messages": messages,
    }


# ============================================================
# Harness for a single scenario
# ============================================================

def run_pinned_scenario(
    scenario_name: str,
    generate_fn,
    judge_fn,
    judge_constraint: str,
    final_query: str,
    num_seeds: int = 30,
    budget: int = 300,
    pin_tokens: int = PIN_TOKENS,
    out_csv: Optional[str] = None,
) -> List[Dict]:
    rows = []

    for seed in range(num_seeds):
        history, fq = generate_fn(seed)
        result = run_pinned_live(history, fq, budget, judge_fn, judge_constraint, pin_tokens)

        row = {
            "scenario": scenario_name,
            "seed": seed,
            "method": "PinnedConstraints",
            "budget": budget,
            "pin_tokens": pin_tokens,
            "pass": result["pass"],
            "used_tokens": result["used_tokens"],
            "latency_s": result["latency_s"],
            "judge_confidence": result["judge"].get("confidence", ""),
            "fail_reasons": ";".join(result["judge"].get("fail_reasons", [])),
        }
        rows.append(row)
        print(f"[Pinned | {scenario_name} | seed={seed} | budget={budget}] pass={result['pass']} tokens={result['used_tokens']}")

    if out_csv:
        _write_csv(rows, out_csv)

    return rows


def _write_csv(rows: List[Dict], path: str) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


# ============================================================
# Standalone entry point
# ============================================================

if __name__ == "__main__":
    from scenarios import generate_medication_dialogue, MED_JUDGE_CONSTRAINT, MED_FINAL_QUERY
    from judge_medication import llm_judge_medication

    run_pinned_scenario(
        scenario_name="medication",
        generate_fn=generate_medication_dialogue,
        judge_fn=llm_judge_medication,
        judge_constraint=MED_JUDGE_CONSTRAINT,
        final_query=MED_FINAL_QUERY,
        num_seeds=5,
        budget=300,
        out_csv="results_pinned_medication_300.csv",
    )
