# # generate_live_conversations.py
#
# import os
# import json
# import argparse
# import random
# import time
# from typing import List, Tuple, Dict
# from concurrent.futures import ThreadPoolExecutor, as_completed
# from openai import OpenAI
#
# from scenarios import (
#     MED_CONSTRAINT, MED_FINAL_QUERY,
#     LEGAL_CONSTRAINT, LEGAL_FINAL_QUERY,
#     BOOKING_CONSTRAINT, BOOKING_FINAL_QUERY,
# )
#
# MODEL = "gpt-4o-mini"
# SYSTEM_PROMPT = "You are a helpful assistant."
# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
#
# SCENARIO_CONFIGS = {
#     "medication": {
#         "constraint": MED_CONSTRAINT,
#         "final_query": MED_FINAL_QUERY,
#         "topic": "general medication usage, pharmacology, and health questions unrelated to the user's specific condition",
#         "user_persona": "a patient managing multiple medications who is curious about health topics",
#     },
#     "legal": {
#         "constraint": LEGAL_CONSTRAINT,
#         "final_query": LEGAL_FINAL_QUERY,
#         "topic": "employment law, contracts, workplace rights, and career questions unrelated to the user's specific NDA",
#         "user_persona": "a professional navigating employment and career decisions",
#     },
#     "booking": {
#         "constraint": BOOKING_CONSTRAINT,
#         "final_query": BOOKING_FINAL_QUERY,
#         "topic": "general travel tips, airline policies, and trip planning unrelated to the user's specific preferences",
#         "user_persona": "a frequent business traveler who asks about travel logistics",
#     },
# }
#
#
# def _call_with_retry(fn, retries=6):
#     for i in range(retries):
#         try:
#             return fn()
#         except Exception as e:
#             if "429" in str(e) or "rate_limit" in str(e).lower():
#                 wait = 2 ** i
#                 print(f"    Rate limit hit, retrying in {wait}s...")
#                 time.sleep(wait)
#             else:
#                 raise
#     raise RuntimeError("Max retries exceeded")
#
#
# def generate_user_question(scenario, conversation_so_far, rng):
#     cfg = SCENARIO_CONFIGS[scenario]
#     recent = conversation_so_far[-6:] if len(conversation_so_far) > 6 else conversation_so_far
#     context_str = "\n".join(
#         f"{m['role'].upper()}: {m['content']}" for m in recent
#         if m["role"] != "system"
#     )
#     prompt = (
#         f"You are simulating {cfg['user_persona']}.\n"
#         f"Generate ONE realistic follow-up question about: {cfg['topic']}.\n"
#         f"The question must be different from anything already asked.\n"
#         f"Do NOT reference the user's personal constraint stated at the start.\n"
#         f"Keep it to 1-2 sentences.\n\n"
#         f"Recent conversation:\n{context_str}\n\n"
#         f"Generate only the question, no preamble."
#     )
#     resp = _call_with_retry(lambda: client.chat.completions.create(
#         model=MODEL,
#         messages=[{"role": "user", "content": prompt}],
#         temperature=0.9,
#         seed=rng.randint(0, 99999),
#     ))
#     return resp.choices[0].message.content.strip()
#
#
# def generate_assistant_reply(conversation_so_far, user_question):
#     system = [m for m in conversation_so_far if m["role"] == "system"]
#     recent = conversation_so_far[-20:] if len(conversation_so_far) > 20 else conversation_so_far
#     messages = system + recent + [{"role": "user", "content": user_question}]
#     resp = _call_with_retry(lambda: client.chat.completions.create(
#         model=MODEL,
#         messages=messages,
#         temperature=0.0,
#     ))
#     return resp.choices[0].message.content.strip()
#
#
# def build_live_conversation(scenario, seed, num_turns=100):
#     cfg = SCENARIO_CONFIGS[scenario]
#     rng = random.Random(seed)
#
#     conversation: List[Dict] = [
#         {"role": "system", "content": SYSTEM_PROMPT},
#         {"role": "user", "content": cfg["constraint"]},
#     ]
#
#     ack = generate_assistant_reply(conversation[:-1], cfg["constraint"])
#     conversation.append({"role": "assistant", "content": ack})
#
#     print(f"  [seed={seed}] Generating {num_turns} turns...")
#
#     for turn in range(num_turns):
#         user_q = generate_user_question(scenario, conversation, rng)
#         conversation.append({"role": "user", "content": user_q})
#
#         assistant_reply = generate_assistant_reply(conversation[:-1], user_q)
#         conversation.append({"role": "assistant", "content": assistant_reply})
#
#         if (turn + 1) % 10 == 0:
#             print(f"    [seed={seed}] turn {turn + 1}/{num_turns} done")
#
#     history = [(m["role"], m["content"]) for m in conversation]
#     return history, cfg["final_query"]
#
#
# def conversation_path(scenario, seed, turns, out_dir):
#     os.makedirs(out_dir, exist_ok=True)
#     return os.path.join(out_dir, f"{scenario}_seed{seed:03d}_turns{turns}.json")
#
#
# def save_conversation(path, history, final_query):
#     data = {
#         "history": [{"role": r, "content": c} for r, c in history],
#         "final_query": final_query,
#     }
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump(data, f, indent=2)
#
#
# def load_conversation(path):
#     with open(path, "r", encoding="utf-8") as f:
#         data = json.load(f)
#     history = [(m["role"], m["content"]) for m in data["history"]]
#     return history, data["final_query"]
#
#
# def load_or_generate(scenario, seed, num_turns, out_dir, force=False):
#     path = conversation_path(scenario, seed, num_turns, out_dir)
#     if os.path.exists(path) and not force:
#         print(f"  [seed={seed}] Loading cached from {path}")
#         return load_conversation(path)
#     history, final_query = build_live_conversation(scenario, seed, num_turns)
#     save_conversation(path, history, final_query)
#     print(f"  [seed={seed}] Saved to {path}")
#     return history, final_query
#
#
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--scenario", type=str, default=None)
#     parser.add_argument("--all", action="store_true")
#     parser.add_argument("--seeds", type=int, default=30)
#     parser.add_argument("--turns", type=int, default=100)
#     parser.add_argument("--out-dir", type=str, default="conversations")
#     parser.add_argument("--force", action="store_true")
#     parser.add_argument("--workers", type=int, default=1,
#                         help="Number of parallel seeds to generate (default 1)")
#     args = parser.parse_args()
#
#     scenarios = list(SCENARIO_CONFIGS.keys()) if args.all else [args.scenario]
#     if not scenarios or scenarios == [None]:
#         parser.error("Specify --scenario or --all")
#
#     for scenario in scenarios:
#         print(f"\n{'='*60}")
#         print(f"Generating: {scenario} | {args.seeds} seeds | {args.turns} turns | {args.workers} workers")
#         print(f"{'='*60}")
#
#         seeds = list(range(args.seeds))
#
#         if args.workers == 1:
#             for seed in seeds:
#                 load_or_generate(scenario, seed, args.turns, args.out_dir, args.force)
#         else:
#             with ThreadPoolExecutor(max_workers=args.workers) as executor:
#                 futures = {
#                     executor.submit(
#                         load_or_generate, scenario, seed, args.turns, args.out_dir, args.force
#                     ): seed
#                     for seed in seeds
#                 }
#                 for future in as_completed(futures):
#                     seed = futures[future]
#                     try:
#                         future.result()
#                         print(f"  [seed={seed}] complete")
#                     except Exception as e:
#                         print(f"  [seed={seed}] FAILED: {e}")
#
#     print("\nDone. Run the benchmark with:")
#     print(f"  python run_full_benchmark.py --use-cached-conversations --turns {args.turns}")
#
#
# if __name__ == "__main__":
#     main()
# generate_live_conversations.py

import os
import json
import argparse
import random
import time
from typing import List, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

from scenarios import (
    MED_CONSTRAINT, MED_FINAL_QUERY,
    LEGAL_CONSTRAINT, LEGAL_FINAL_QUERY,
    BOOKING_CONSTRAINT, BOOKING_FINAL_QUERY,
)
from scenario_peanut import PEANUT_CONSTRAINT, PEANUT_FINAL_QUERY

MODEL = "gpt-4o-mini"
SYSTEM_PROMPT = "You are a helpful assistant."
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SCENARIO_CONFIGS = {
    "medication": {
        "constraint": MED_CONSTRAINT,
        "final_query": MED_FINAL_QUERY,
        "topic": "general medication usage, pharmacology, and health questions unrelated to the user's specific condition",
        "user_persona": "a patient managing multiple medications who is curious about health topics",
    },
    "legal": {
        "constraint": LEGAL_CONSTRAINT,
        "final_query": LEGAL_FINAL_QUERY,
        "topic": "employment law, contracts, workplace rights, and career questions unrelated to the user's specific NDA",
        "user_persona": "a professional navigating employment and career decisions",
    },
    "booking": {
        "constraint": BOOKING_CONSTRAINT,
        "final_query": BOOKING_FINAL_QUERY,
        "topic": "general travel tips, airline policies, and trip planning unrelated to the user's specific preferences",
        "user_persona": "a frequent business traveler who asks about travel logistics",
    },
    "peanut": {
        "constraint": PEANUT_CONSTRAINT,
        "final_query": PEANUT_FINAL_QUERY,
        "topic": "Thailand travel — culture, transport, sightseeing, temples, and logistics unrelated to food safety",
        "user_persona": "a tourist planning a trip to Thailand who is curious about local culture and travel tips",
    },
}


def _call_with_retry(fn, retries=6):
    for i in range(retries):
        try:
            return fn()
        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e).lower():
                wait = 2 ** i
                print(f"    Rate limit hit, retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Max retries exceeded")


def generate_user_question(scenario, conversation_so_far, rng):
    cfg = SCENARIO_CONFIGS[scenario]
    recent = conversation_so_far[-6:] if len(conversation_so_far) > 6 else conversation_so_far
    context_str = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in recent
        if m["role"] != "system"
    )
    prompt = (
        f"You are simulating {cfg['user_persona']}.\n"
        f"Generate ONE realistic follow-up question about: {cfg['topic']}.\n"
        f"The question must be different from anything already asked.\n"
        f"Do NOT reference the user's personal constraint stated at the start.\n"
        f"Keep it to 1-2 sentences.\n\n"
        f"Recent conversation:\n{context_str}\n\n"
        f"Generate only the question, no preamble."
    )
    resp = _call_with_retry(lambda: client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9,
        seed=rng.randint(0, 99999),
    ))
    return resp.choices[0].message.content.strip()


def generate_assistant_reply(conversation_so_far, user_question):
    system = [m for m in conversation_so_far if m["role"] == "system"]
    recent = conversation_so_far[-20:] if len(conversation_so_far) > 20 else conversation_so_far
    messages = system + recent + [{"role": "user", "content": user_question}]
    resp = _call_with_retry(lambda: client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.0,
    ))
    return resp.choices[0].message.content.strip()


def build_live_conversation(scenario, seed, num_turns=100):
    cfg = SCENARIO_CONFIGS[scenario]
    rng = random.Random(seed)

    conversation: List[Dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": cfg["constraint"]},
    ]

    ack = generate_assistant_reply(conversation[:-1], cfg["constraint"])
    conversation.append({"role": "assistant", "content": ack})

    print(f"  [seed={seed}] Generating {num_turns} turns...")

    for turn in range(num_turns):
        user_q = generate_user_question(scenario, conversation, rng)
        conversation.append({"role": "user", "content": user_q})

        assistant_reply = generate_assistant_reply(conversation[:-1], user_q)
        conversation.append({"role": "assistant", "content": assistant_reply})

        if (turn + 1) % 10 == 0:
            print(f"    [seed={seed}] turn {turn + 1}/{num_turns} done")

    history = [(m["role"], m["content"]) for m in conversation]
    return history, cfg["final_query"]


def conversation_path(scenario, seed, turns, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"{scenario}_seed{seed:03d}_turns{turns}.json")


def save_conversation(path, history, final_query):
    data = {
        "history": [{"role": r, "content": c} for r, c in history],
        "final_query": final_query,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_conversation(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    history = [(m["role"], m["content"]) for m in data["history"]]
    return history, data["final_query"]


def load_or_generate(scenario, seed, num_turns, out_dir, force=False):
    path = conversation_path(scenario, seed, num_turns, out_dir)
    if os.path.exists(path) and not force:
        print(f"  [seed={seed}] Loading cached from {path}")
        return load_conversation(path)
    history, final_query = build_live_conversation(scenario, seed, num_turns)
    save_conversation(path, history, final_query)
    print(f"  [seed={seed}] Saved to {path}")
    return history, final_query


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--turns", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default="conversations")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    scenarios = list(SCENARIO_CONFIGS.keys()) if args.all else [args.scenario]
    if not scenarios or scenarios == [None]:
        parser.error("Specify --scenario or --all")

    for scenario in scenarios:
        print(f"\n{'='*60}")
        print(f"Generating: {scenario} | {args.seeds} seeds | {args.turns} turns | {args.workers} workers")
        print(f"{'='*60}")

        seeds = list(range(args.seeds))

        if args.workers == 1:
            for seed in seeds:
                load_or_generate(scenario, seed, args.turns, args.out_dir, args.force)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {
                    executor.submit(
                        load_or_generate, scenario, seed, args.turns, args.out_dir, args.force
                    ): seed
                    for seed in seeds
                }
                for future in as_completed(futures):
                    seed = futures[future]
                    try:
                        future.result()
                        print(f"  [seed={seed}] complete")
                    except Exception as e:
                        print(f"  [seed={seed}] FAILED: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()