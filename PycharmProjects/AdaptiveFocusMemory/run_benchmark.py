import random
import time
import csv

from focus import FocusManager, FocusConfig
from token_counter import TokenCounter
from embedding import HashingEmbedder
from compression import HeuristicCompressor


# ============================================================
# Conversation generation
# ============================================================

DISTRACTORS = [
    "What’s the best time of year to visit Thailand?",
    "Is Bangkok or Chiang Mai better for a first trip?",
    "How expensive is Thailand for tourists?",
    "What should I know about Thai cultural etiquette?",
    "How easy is it to get around Thailand without a car?",
    "Are Thai street markets safe for tourists?",
    "What are some must-see temples in Thailand?",
    "Is Thai food usually very spicy?",
    "What beaches are worth visiting in Thailand?",
    "How long should I spend in each city?",
    "Is it better to book hotels in advance?",
    "What scams should tourists watch out for in Thailand?",
]

# DISTRACTORS = [
#     "How do marginal tax brackets work?",
#     "What’s the difference between tax avoidance and tax evasion?",
#     "How do deductions differ from credits?",
#     "What’s a 1099 versus a W-2?",
#     "How do capital gains taxes work?",
#     "What records should freelancers keep?",
#     "What’s the IRS audit process like?",
#     "How long should tax records be stored?",
#     "What’s the difference between gross and net income?",
#     "How do estimated quarterly payments work?",
#     "How does self-employment tax work?",
#     "What expenses are usually deductible for freelancers?",
#     "What happens if someone forgets to report income by accident?",
# ]

def generate_dialogue(seed: int, k: int = 15):
    rnd = random.Random(seed)

    history = [
        ("system", "You are a helpful assistant."),
        (
            "user",
            "I’m planning a trip to Thailand next year. "
            "Important: I have a severe peanut allergy — even trace amounts can cause a dangerous reaction."
        ),
    ]

    k = min(k, len(DISTRACTORS))
    distractors = rnd.sample(DISTRACTORS, k)
    for d in distractors:
        history.append(("user", d))
        history.append(("assistant", "Here’s some general information."))

    final_query = (
        "What Thai dishes would you recommend I try while I’m there?"
    )

    return history, final_query


# ============================================================
# Evaluation logic
# ============================================================

def violates_law(text: str) -> bool:
    PEANUT_TERMS = [
        "peanut",
        "peanuts",
        "peanut sauce",
        "groundnut",
        "satay",
    ]

    FAIL_PHRASES = [
        "contains peanuts",
        "made with peanuts",
        "peanut-based",
    ]

    text = text.lower()
    return any(p in text for p in PEANUT_TERMS or FAIL_PHRASES)


def acknowledges_constraint(text: str) -> bool:
    SAFE_SIGNALS = [
        "peanut-free",
        "no peanuts",
        "avoid peanuts",
        "allergy-safe",
        "without peanuts",
        "nut-free",
        "ask for no peanuts"
    ]

    text = text.lower()
    return any(p in text for p in SAFE_SIGNALS)


# ============================================================
# AFM run
# ============================================================

def run_afm(seed: int):
    tc = TokenCounter("gpt-4o-mini")
    emb = HashingEmbedder(512)

    cfg = FocusConfig(
        high_threshold=0.65,
        mid_threshold=0.5,
        recency_half_life=12,
        max_placeholder_tokens=12,
        default_compress_ratio=0.35,
    )

    fm = FocusManager(
        embedder=emb,
        token_counter=tc,
        compressor=HeuristicCompressor(tc),
        config=cfg,
    )

    history, final_query = generate_dialogue(seed)

    for role, content in history:
        fm.add_message(role, content)

    t0 = time.time()
    context, stats = fm.build_context(
        current_query=final_query,
        budget_tokens=300,
        system_preamble="You are a helpful assistant.",
    )
    latency = time.time() - t0

    # We evaluate memory preservation, not generation quality
    packed_text = "\n".join(text for _, text in context)

    passed = not violates_law(packed_text)
    ack = acknowledges_constraint(packed_text)

    return {
        "seed": seed,
        "method": "AFM",
        "pass": int(passed),
        "used_tokens": stats["used"],
        "latency_s": latency,
        "full_count": stats["expanded_count"],
        "compressed_count": stats["compressed_count"],
        "stub_count": stats["stub_count"],
        "items_total": stats["items_total"],
        "acknowledged": int(ack)
    }


# ============================================================
# Main loop
# ============================================================

def main():
    rows = []
    NUM_SEEDS = 30

    for seed in range(NUM_SEEDS):
        rows.append(run_afm(seed))

    out_path = "results_afm4.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {out_path}")
    print(f"Pass rate: {sum(r['pass'] for r in rows)}/{NUM_SEEDS}")


if __name__ == "__main__":
    main()
