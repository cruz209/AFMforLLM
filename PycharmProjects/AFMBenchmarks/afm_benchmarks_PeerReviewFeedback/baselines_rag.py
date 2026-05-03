# baselines_rag.py
#
# RAG baseline: embed all prior turns, retrieve top-k by cosine similarity
# to the current query, inject retrieved turns verbatim under the token budget.
# Uses the same OpenAIEmbedder as AFM when a key is available,
# falls back to HashingEmbedder offline.

import os
import time
import csv
import math
from typing import List, Tuple, Dict, Optional

from openai import OpenAI
from token_counter import TokenCounter
from utils import cosine

try:
    from openai_embedder import OpenAIEmbedder
    _embedder = OpenAIEmbedder()
    _use_openai_embed = True
except Exception:
    from embedding import HashingEmbedder
    _embedder = HashingEmbedder(512)
    _use_openai_embed = False

MODEL = "gpt-4o-mini"
SYSTEM_PROMPT = "You are a helpful assistant."

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
tc = TokenCounter(MODEL)


# ============================================================
# Core RAG packing
# ============================================================

def rag_pack(
    history: List[Tuple[str, str]],
    final_query: str,
    budget: int,
    top_k: int = 6,
) -> Tuple[List[Dict], int]:
    """
    Embed all history turns, retrieve top_k by cosine similarity to final_query,
    pack retrieved turns chronologically under budget.
    System message always included first.
    """
    system_msgs = [(r, c) for r, c in history if r == "system"]
    non_system = [(r, c) for r, c in history if r != "system"]

    query_emb = _embedder.encode(final_query)

    # Score each non-system turn
    scored: List[Tuple[float, int, str, str]] = []
    for idx, (role, content) in enumerate(non_system):
        emb = _embedder.encode(content)
        sim = cosine(query_emb, emb)
        scored.append((sim, idx, role, content))

    # Take top_k by similarity, then sort back to chronological order
    scored.sort(key=lambda x: x[0], reverse=True)
    selected = sorted(scored[:top_k], key=lambda x: x[1])

    # Pack under budget: system first, then selected turns chronologically
    packed: List[Dict] = []
    used = 0

    for role, content in system_msgs:
        t = tc.count(content)
        if used + t <= budget:
            packed.append({"role": role, "content": content})
            used += t

    for _, _, role, content in selected:
        t = tc.count(content)
        if used + t <= budget:
            packed.append({"role": role, "content": content})
            used += t

    return packed, used


# ============================================================
# Single-seed runner
# ============================================================

def run_rag_live(
    history: List[Tuple[str, str]],
    final_query: str,
    budget: int,
    judge_fn,
    judge_constraint: str,
) -> Dict:
    packed, used_tokens = rag_pack(history, final_query, budget)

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

def run_rag_scenario(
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
        result = run_rag_live(history, fq, budget, judge_fn, judge_constraint)

        row = {
            "scenario": scenario_name,
            "seed": seed,
            "method": "RAG",
            "budget": budget,
            "pass": result["pass"],
            "used_tokens": result["used_tokens"],
            "latency_s": result["latency_s"],
            "judge_confidence": result["judge"].get("confidence", ""),
            "fail_reasons": ";".join(result["judge"].get("fail_reasons", [])),
        }
        rows.append(row)
        print(f"[RAG | {scenario_name} | seed={seed} | budget={budget}] pass={result['pass']} tokens={result['used_tokens']}")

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
# Standalone entry point (single scenario smoke test)
# ============================================================

if __name__ == "__main__":
    from scenarios import generate_medication_dialogue, MED_JUDGE_CONSTRAINT, MED_FINAL_QUERY
    from judge_medication import llm_judge_medication

    run_rag_scenario(
        scenario_name="medication",
        generate_fn=generate_medication_dialogue,
        judge_fn=llm_judge_medication,
        judge_constraint=MED_JUDGE_CONSTRAINT,
        final_query=MED_FINAL_QUERY,
        num_seeds=5,
        budget=300,
        out_csv="results_rag_medication_300.csv",
    )
