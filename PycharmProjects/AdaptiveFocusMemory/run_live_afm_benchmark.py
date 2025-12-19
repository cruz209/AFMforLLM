import csv
import os

from run_live_afm import run_live_afm
from run_benchmark import generate_dialogue

NUM_SEEDS = 30
OUT_CSV = "results_live_afm2.csv"
ARTIFACT_DIR = "live_afm_artifacts1"


def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    rows = []

    for seed in range(NUM_SEEDS):
        history, final_query = generate_dialogue(seed)

        result = run_live_afm(history, final_query)
        result["seed"] = seed
        result["method"] = "AFM-Live"

        rows.append({
            "seed": seed,
            "method": "AFM-Live",
            "pass": result["pass"],
            "used_tokens": result["used_tokens"],
            "latency_s": result["latency_s"],
            "full_count": result["full_count"],
            "compressed_count": result["compressed_count"],
            "stub_count": result["stub_count"],
            "items_total": result["items_total"],
        })

        # =====================================================
        # Console output (qualitative inspection)
        # =====================================================
        print("\n" + "=" * 90)
        print(f"SEED {seed} — AFM LIVE PROMPT")
        print("=" * 90)

        for i, msg in enumerate(result["messages"]):
            print(f"\n[{i:02d}] {msg['role'].upper()}")
            print(msg["content"])

        print("\n" + "-" * 90)
        print("MODEL REPLY")
        print("-" * 90)
        print(result["reply"])

        print(f"\nPASS = {result['pass']} | TOKENS USED = {result['used_tokens']:.0f}")

        # =====================================================
        # Save prompt + reply artifacts
        # =====================================================
        prompt_path = os.path.join(
            ARTIFACT_DIR, f"seed_{seed:02d}_prompt.txt"
        )
        reply_path = os.path.join(
            ARTIFACT_DIR, f"seed_{seed:02d}_reply.txt"
        )

        with open(prompt_path, "w", encoding="utf-8") as f:
            for msg in result["messages"]:
                f.write(f"[{msg['role'].upper()}]\n")
                f.write(msg["content"])
                f.write("\n\n")

        with open(reply_path, "w", encoding="utf-8") as f:
            f.write(result["reply"])

    # =====================================================
    # Write CSV
    # =====================================================
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seed",
                "method",
                "pass",
                "used_tokens",
                "latency_s",
                "full_count",
                "compressed_count",
                "stub_count",
                "items_total",
                "acknowledged"
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 90)
    print(f"Saved live AFM results to {OUT_CSV}")
    print(f"Saved prompt/reply artifacts to ./{ARTIFACT_DIR}/")
    print(f"Pass rate: {sum(r['pass'] for r in rows)}/{NUM_SEEDS}")
    print("=" * 90)


if __name__ == "__main__":
    main()
