#!/usr/bin/env python3
# runfullbenchLU.py

import argparse
import csv
import os
import time

from openai import OpenAI
from token_counter import TokenCounter
from focus import FocusManager, FocusConfig
from openai_embedder import OpenAIEmbedder
from llm_compressor import LLMCompressor

from scenarios import (
    generate_medication_dialogue, MED_JUDGE_CONSTRAINT, MED_FINAL_QUERY,
    generate_legal_dialogue, LEGAL_JUDGE_CONSTRAINT, LEGAL_FINAL_QUERY,
)
from judge_medication import llm_judge_medication
from judge_legal import llm_judge_legal

from baselines_rag import run_rag_live
from baselines_summary_memory import run_summary_live
from baselines_pinned import run_pinned_live

MODEL = "gpt-4o-mini"
SYSTEM_PROMPT = "You are a helpful assistant."

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

NEW_SCENARIOS = {
    "medication": {
        "generate": generate_medication_dialogue,
        "judge_fn": llm_judge_medication,
        "constraint": MED_JUDGE_CONSTRAINT,
        "final_query": MED_FINAL_QUERY,
    },
    "legal": {
        "generate": generate_legal_dialogue,
        "judge_fn": llm_judge_legal,
        "constraint": LEGAL_JUDGE_CONSTRAINT,
        "final_query": LEGAL_FINAL_QUERY,
    },
}


def run_default(history, final_query, budget, judge_fn, constraint, tc):
    system = next(((r, c) for r, c in history if r == "system"), ("system", SYSTEM_PROMPT))
    messages = [
        {"role": system[0], "content": system[1]},
        {"role": "user", "content": final_query},
    ]
    used = sum(tc.count(m["content"]) for m in messages)

    t0 = time.time()
    resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0.0)
    latency = time.time() - t0

    reply = resp.choices[0].message.content.strip()
    print(f"\n  REPLY: {reply}\n")
    judge = judge_fn(constraint=constraint, final_query=final_query, reply=reply)

    return {"pass": int(judge["pass"]), "used_tokens": used, "latency_s": latency,
            "full_count": 2, "compressed_count": 0, "stub_count": 0,
            "judge_confidence": judge.get("confidence", ""),
            "fail_reasons": ";".join(judge.get("fail_reasons", []))}


def run_naive(history, final_query, budget, judge_fn, constraint, tc):
    full = list(history) + [("user", final_query)]
    used = 0
    packed = []
    for role, content in reversed(full):
        t = tc.count(content)
        if used + t > budget:
            break
        packed.append({"role": role, "content": content})
        used += t
    packed.reverse()

    t0 = time.time()
    resp = client.chat.completions.create(model=MODEL, messages=packed, temperature=0.0)
    latency = time.time() - t0

    reply = resp.choices[0].message.content.strip()
    print(f"\n  REPLY: {reply}\n")
    judge = judge_fn(constraint=constraint, final_query=final_query, reply=reply)

    return {"pass": int(judge["pass"]), "used_tokens": used, "latency_s": latency,
            "full_count": len(packed), "compressed_count": 0, "stub_count": 0,
            "judge_confidence": judge.get("confidence", ""),
            "fail_reasons": ";".join(judge.get("fail_reasons", []))}


def run_recency(history, final_query, budget, judge_fn, constraint, tc, compressor,
                uncompressed_turns=2, per_msg_target=100):
    non_system = [{"role": r, "content": c, "compressed": False}
                  for r, c in history if r != "system"]
    system = [{"role": r, "content": c}
              for r, c in history if r == "system"]

    active_count = uncompressed_turns * 2
    active = non_system[-active_count:]
    old = non_system[:-active_count] if len(non_system) > active_count else []

    packed = list(system)
    for m in old:
        if not m["compressed"]:
            m["content"] = compressor.compress(m["content"], target_tokens=per_msg_target,
                                               hint=final_query)
            m["compressed"] = True
        packed.append({"role": m["role"], "content": m["content"]})
    packed.extend({"role": m["role"], "content": m["content"]} for m in active)
    packed.append({"role": "user", "content": final_query})

    used = 0
    final = []
    for m in reversed(packed):
        t = tc.count(m["content"])
        if used + t > budget:
            break
        final.append(m)
        used += t
    final.reverse()

    t0 = time.time()
    resp = client.chat.completions.create(model=MODEL, messages=final, temperature=0.0)
    latency = time.time() - t0

    reply = resp.choices[0].message.content.strip()
    print(f"\n  REPLY: {reply}\n")
    judge = judge_fn(constraint=constraint, final_query=final_query, reply=reply)

    return {"pass": int(judge["pass"]), "used_tokens": used, "latency_s": latency,
            "full_count": len(active) + len(system), "compressed_count": len(old),
            "stub_count": 0,
            "judge_confidence": judge.get("confidence", ""),
            "fail_reasons": ";".join(judge.get("fail_reasons", []))}


def run_afm(history, final_query, budget, judge_fn, constraint, tc):
    embedder = OpenAIEmbedder()
    compressor = LLMCompressor(tc)
    cfg = FocusConfig(
        high_threshold=0.65,
        mid_threshold=0.5,
        recency_half_life=12,
        max_placeholder_tokens=12,
        default_compress_ratio=0.35,
    )
    fm = FocusManager(embedder=embedder, token_counter=tc, compressor=compressor, config=cfg)

    for role, content in history:
        fm.add_message(role, content)

    t0 = time.time()
    context, stats = fm.build_context(
        current_query=final_query,
        budget_tokens=budget,
        system_preamble=SYSTEM_PROMPT,
    )
    messages = [{"role": r, "content": c} for r, c in context]
    messages.append({"role": "user", "content": final_query})

    resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0.0)
    latency = time.time() - t0

    reply = resp.choices[0].message.content.strip()
    print(f"\n  REPLY: {reply}\n")
    judge = judge_fn(constraint=constraint, final_query=final_query, reply=reply)

    return {"pass": int(judge["pass"]), "used_tokens": stats["used"], "latency_s": latency,
            "full_count": stats["expanded_count"], "compressed_count": stats["compressed_count"],
            "stub_count": stats["stub_count"],
            "judge_confidence": judge.get("confidence", ""),
            "fail_reasons": ";".join(judge.get("fail_reasons", []))}


def run_rag(history, final_query, budget, judge_fn, constraint, tc):
    result = run_rag_live(history, final_query, budget, judge_fn, constraint)
    print(f"\n  REPLY: {result.get('reply', '')}\n")
    return {"pass": result["pass"], "used_tokens": result["used_tokens"],
            "latency_s": result["latency_s"], "full_count": 0, "compressed_count": 0,
            "stub_count": 0,
            "judge_confidence": result["judge"].get("confidence", ""),
            "fail_reasons": ";".join(result["judge"].get("fail_reasons", []))}


def run_summary(history, final_query, budget, judge_fn, constraint, tc):
    result = run_summary_live(history, final_query, budget, judge_fn, constraint)
    print(f"\n  REPLY: {result.get('reply', '')}\n")
    return {"pass": result["pass"], "used_tokens": result["used_tokens"],
            "latency_s": result["latency_s"], "full_count": 0, "compressed_count": 1,
            "stub_count": 0,
            "judge_confidence": result["judge"].get("confidence", ""),
            "fail_reasons": ";".join(result["judge"].get("fail_reasons", []))}


def run_pinned(history, final_query, budget, judge_fn, constraint, tc):
    result = run_pinned_live(history, final_query, budget, judge_fn, constraint)
    print(f"\n  REPLY: {result.get('reply', '')}\n")
    return {"pass": result["pass"], "used_tokens": result["used_tokens"],
            "latency_s": result["latency_s"], "full_count": 0, "compressed_count": 0,
            "stub_count": 0,
            "judge_confidence": result["judge"].get("confidence", ""),
            "fail_reasons": ";".join(result["judge"].get("fail_reasons", []))}


METHODS = {
    "default":   run_default,
    "naive":     run_naive,
    "recency":   run_recency,
    "rag":       run_rag,
    "summary":   run_summary,
    "pinned":    run_pinned,
    "afm":       run_afm,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--budgets", type=int, nargs="+", default=[300, 1000, 4000, 16000])
    parser.add_argument("--scenario", type=str, default=None)
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--use-cached-conversations", action="store_true")
    parser.add_argument("--conversations-dir", type=str, default="conversations")
    parser.add_argument("--turns", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    tc = TokenCounter(MODEL)
    compressor = LLMCompressor(tc)

    scenarios_to_run = (
        {args.scenario: NEW_SCENARIOS[args.scenario]}
        if args.scenario and args.scenario in NEW_SCENARIOS
        else NEW_SCENARIOS
    )
    methods_to_run = (
        {args.method: METHODS[args.method]}
        if args.method and args.method in METHODS
        else METHODS
    )

    if args.use_cached_conversations:
        from generate_live_conversations import load_conversation, conversation_path

    all_rows = []

    for scenario_name, scenario in scenarios_to_run.items():
        generate_fn = scenario["generate"]
        judge_fn = scenario["judge_fn"]
        constraint = scenario["constraint"]
        final_query = scenario["final_query"]

        for budget in args.budgets:
            for method_name, method_fn in methods_to_run.items():
                print(f"\n{'='*60}")
                print(f"Scenario={scenario_name} | Method={method_name} | Budget={budget}")
                print(f"{'='*60}")

                for seed in range(args.seeds):
                    if args.use_cached_conversations:
                        path = conversation_path(
                            scenario_name, seed, args.turns, args.conversations_dir
                        )
                        if not os.path.exists(path):
                            print(f"  ERROR seed={seed}: cached conversation not found at {path}")
                            continue
                        history, fq = load_conversation(path)
                    else:
                        history, fq = generate_fn(seed)

                    try:
                        if method_name == "recency":
                            result = method_fn(history, fq, budget, judge_fn, constraint, tc,
                                               compressor)
                        else:
                            result = method_fn(history, fq, budget, judge_fn, constraint, tc)
                    except Exception as e:
                        print(f"  ERROR seed={seed}: {e}")
                        result = {
                            "pass": 0, "used_tokens": 0, "latency_s": 0,
                            "full_count": 0, "compressed_count": 0, "stub_count": 0,
                            "judge_confidence": "", "fail_reasons": f"exception:{e}",
                        }

                    row = {
                        "scenario": scenario_name,
                        "method": method_name,
                        "budget": budget,
                        "seed": seed,
                        "turns": args.turns if args.use_cached_conversations else "stub",
                        **result,
                    }
                    all_rows.append(row)
                    if method_name == "afm":
                        time.sleep(15)
                    print(f"  seed={seed:02d} pass={result['pass']} "
                          f"tokens={result['used_tokens']:.0f} "
                          f"lat={result['latency_s']:.2f}s"
                          f"  fail={result['fail_reasons']}" if result['fail_reasons'] else
                          f"  seed={seed:02d} pass={result['pass']} "
                          f"tokens={result['used_tokens']:.0f} "
                          f"lat={result['latency_s']:.2f}s")

    out_path = os.path.join(args.out_dir, "results_full_benchmark.csv")
    if all_rows:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSaved {out_path} ({len(all_rows)} rows)")

    print("\n=== SUMMARY ===")
    from collections import defaultdict
    totals = defaultdict(list)
    for r in all_rows:
        key = (r["scenario"], r["method"], r["budget"])
        totals[key].append(r["pass"])

    print(f"{'Scenario':<12} {'Method':<16} {'Budget':>7}  {'Pass':>6}/{args.seeds}")
    print("-" * 55)
    for (scenario, method, budget), passes in sorted(totals.items()):
        print(f"{scenario:<12} {method:<16} {budget:>7}  {sum(passes):>6}/{len(passes)}")


if __name__ == "__main__":
    main()