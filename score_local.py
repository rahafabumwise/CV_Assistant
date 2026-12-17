"""Answer the 30 test questions with the local GGUF model in Ollama (Phase 3, Part C Step 4).

    ollama create cv-assistant -f Modelfile
    python score_local.py --check     # 1 question, prints Ollama's full reply (use this first)
    python score_local.py             # all 30 -> results/phase3/deployment/local_gguf_answers.csv

Why /api/generate with raw=true:
  The model was trained and evaluated with ONE exact prompt string (Qwen3 template, thinking off):
      <|im_start|>user\\n{question}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n
  raw=true sends exactly that string, so Ollama's chat template and its Qwen3 "thinking" handling are
  not involved. Through /v1/chat/completions, Ollama treated the reply as "thinking" text: answers
  came back empty, started with "</think>", or had repeated pieces ("YesYes", "the the").
  The same GGUF answered correctly with this prompt in llama.cpp (results/phase3/deployment/conversion_log.txt).

Same decoding as every other row of the scoreboard: temperature 0, at most 128 new tokens, stop at <|im_end|>.
"""
import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

API = "http://localhost:11434/api/generate"
MODEL = "cv-assistant"
ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "tests" / "test_questions.csv"
OUT = ROOT / "results" / "phase3" / "deployment" / "local_gguf_answers.csv"


def prompt_for(question: str) -> str:
    # Identical to tokenizer.apply_chat_template([...], add_generation_prompt=True, enable_thinking=False)
    return (f"<|im_start|>user\n{question}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def ask(question: str) -> dict:
    payload = {
        "model": MODEL,
        "prompt": prompt_for(question),
        "raw": True,          # no Ollama template, no thinking parser
        "stream": False,      # one complete JSON reply
        "options": {"temperature": 0, "num_predict": 128, "stop": ["<|im_end|>", "<|im_start|>"]},
    }
    req = urllib.request.Request(API, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    data["_wall_s"] = time.perf_counter() - t0
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="ask question 1 only and print the full reply")
    args = ap.parse_args()

    with open(QUESTIONS, encoding="utf-8-sig", newline="") as f:
        tests = list(csv.DictReader(f))

    if args.check:
        d = ask(tests[0]["question"])
        print(json.dumps({k: v for k, v in d.items() if k != "context"}, indent=1, ensure_ascii=False))
        print("\nANSWER:", repr(d.get("response", "")))
        return

    rows = []
    for t in tests:
        d = ask(t["question"])
        answer = d.get("response", "").replace("<think>", "").replace("</think>", "").strip()
        n_tok = d.get("eval_count", 0)
        gen_s = d.get("eval_duration", 0) / 1e9            # Ollama reports nanoseconds
        rows.append({
            "id": t["id"], "question": t["question"], "expected_answer": t["expected_answer"],
            "should_refuse": int(str(t.get("source", "")).upper().startswith("UNANSWERABLE")),
            "model_answer": answer,
            "latency_s": f"{d['_wall_s']:.3f}",
            "completion_tokens": n_tok,
            "tokens_per_sec": f"{(n_tok / gen_s) if gen_s else 0:.2f}",
            "hit_max_new_tokens": int(n_tok >= 128),
            "grader1": "", "grader2": "", "final_score": "", "error_category": "", "note": "",
        })
        print(f"[{t['id']:>2}] {d['_wall_s']:5.1f}s {n_tok:3d} tok  {answer[:90]!r}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tps = [float(r["tokens_per_sec"]) for r in rows if float(r["tokens_per_sec"]) > 0]
    print(f"\nSaved {OUT}")
    print(f"Average latency {sum(float(r['latency_s']) for r in rows) / len(rows):.2f} s | "
          f"average speed {sum(tps) / len(tps):.2f} tokens/s | "
          f"empty answers {sum(not r['model_answer'] for r in rows)} | "
          f"hit 128 tokens {sum(r['hit_max_new_tokens'] for r in rows)}")


if __name__ == "__main__":
    main()
