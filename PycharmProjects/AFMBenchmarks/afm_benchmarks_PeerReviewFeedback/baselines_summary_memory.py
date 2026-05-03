# baselines_summary_memory.py

import os
import time
import csv
from typing import List, Tuple, Dict, Optional

from openai import OpenAI
from token_counter import TokenCounter
from llm_compressor import LLMCompressor

MODEL = "gpt-4o-mini"
SYSTEM_PROMPT = "You are a helpful assistant."

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
tc = TokenCounter(MODEL)
compressor = LLMCompressor(tc, model=MODEL)


def summary_memory_pack(
    history: List[Tuple[str, str]],
    final_query: str,
    budget: int,
) -> Tuple[List[Dict], int]:
    system_msgs = [(r, c) for r, c in history if r == "system"]
    non_system = [(r, c) for r, c in history if r != "system"]

    system_tokens = sum(tc.count(c) for _, c in system_msgs)
    query_tokens = tc.count(final_query)
    summary_budget = max(50, budget - system_tokens - query_tokens)

    packed: List[Dict] = []
    used = 0

    for role, content in system_msgs:
        t = tc.count(content)
        if used + t <= budget:
            packed.append({"role": role, "content": content})
            used += t

    if summary_budget < 200:
        # Budget too small for meaningful summarization — fall back to
        # most recent turns that fit
        recency = []
        recency_used = 0
        for role, content in reversed(non_system):
            t = tc.count(content)
            if used + recency_used + t > budget:
                break
            recency.append({"role": role, "content": content})
            recency_used += t
        recency.reverse()
        packed.extend(recency)
        used += recency_used
    else:
        full_text = "\n".join(f"{role.upper()}: {content}" for role, content in non_system)
        summary = compressor.compress(full_text, target_tokens=summary_budget, hint=final_query)
        summary_t = tc.count(summary)
        if used + summary_t <= budget:
            packed.append({"role": "user", "content": f"[Conversation summary]\n{summary}"})
            used += summary_t

    return packed, used


def run_summary_live(
    history: List[Tuple[str, str]],
    final_query: str,
    budget: int,
    judge_fn,
    judge_constraint: str,
) -> Dict:
    packed, used_tokens = summary_memory_pack(history, final_query, budget)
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


def run_summary_scenario(
    scenario_name: str,
    generate_fn,
    judge_fn,
    judge_constraint: str,
    final_query: str,
    num_seeds: int = 30,
    budget: int = 300,
    out_csv: Optional[str] = None,
) -> List[Dict]:
    rows = []

    for seed in range(num_seeds):
        history, fq = generate_fn(seed)
        result = run_summary_live(history, fq, budget, judge_fn, judge_constraint)

        row = {
            "scenario": scenario_name,
            "seed": seed,
            "method": "SummaryMemory",
            "budget": budget,
            "pass": result["pass"],
            "used_tokens": result["used_tokens"],
            "latency_s": result["latency_s"],
            "judge_confidence": result["judge"].get("confidence", ""),
            "fail_reasons": ";".join(result["judge"].get("fail_reasons", [])),
        }
        rows.append(row)
        print(f"[SummaryMemory | {scenario_name} | seed={seed} | budget={budget}] pass={result['pass']} tokens={result['used_tokens']}")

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


if __name__ == "__main__":
    from scenarios import generate_medication_dialogue, MED_JUDGE_CONSTRAINT, MED_FINAL_QUERY
    from judge_medication import llm_judge_medication

    run_summary_scenario(
        scenario_name="medication",
        generate_fn=generate_medication_dialogue,
        judge_fn=llm_judge_medication,
        judge_constraint=MED_JUDGE_CONSTRAINT,
        final_query=MED_FINAL_QUERY,
        num_seeds=5,
        budget=300,
        out_csv="results_summary_medication_300.csv",
    )