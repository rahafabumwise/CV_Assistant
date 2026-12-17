import csv
import json
import time
import urllib.request
from pathlib import Path

API_URL = "http://localhost:11434/v1/chat/completions"
MODEL_NAME = "cv-assistant"
REPO_ROOT = Path("CV_Assistant-main") if Path("CV_Assistant-main/tests/test_questions.csv").exists() else Path(".")
QUESTIONS_PATH = REPO_ROOT / "tests/test_questions.csv"
OUT_DIR = REPO_ROOT / "results/phase3/deployment"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ANSWERS_CSV = OUT_DIR / "local_gguf_answers.csv"

def pick_field(row: dict, candidates: list[str], default: str = "") -> str:
    for name in candidates:
        if name in row and row[name] is not None:
            return str(row[name]).strip()
    return default

def ask_local(question: str):
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": question}],
        "temperature": 0,
        "max_tokens": 128,
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    answer = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)
    tps = (completion_tokens / elapsed) if elapsed > 0 and completion_tokens else 0.0
    return answer, elapsed, completion_tokens, tps

with open(QUESTIONS_PATH, encoding="utf-8-sig", newline="") as f:
    tests = list(csv.DictReader(f))

if tests:
    print("CSV columns:", list(tests[0].keys()))

rows = []
print(f"Running {len(tests)} test questions against {API_URL} ({MODEL_NAME})...\n")
for idx, t in enumerate(tests, start=1):
    qid = pick_field(t, ["id", "question_id", "qid"], str(idx))
    question = pick_field(t, ["question", "prompt", "query"])
    expected = pick_field(t, ["expected_answer", "expected", "reference_answer", "answer"])
    should_refuse = pick_field(t, ["should_refuse", "refuse", "is_refusal", "refusal"], "0")

    ans, secs, toks, tps = ask_local(question)
    rows.append({
        "id": qid,
        "question": question,
        "expected_answer": expected,
        "should_refuse": should_refuse,
        "model_answer": ans,
        "latency_s": f"{secs:.3f}",
        "completion_tokens": toks,
        "tokens_per_sec": f"{tps:.2f}",
        "grader1": "",
        "grader2": "",
        "final_score": "",
        "error_category": "",
        "note": "",
    })
    print(f"[{idx:>2}/{len(tests)}] {secs:5.2f}s ({tps:5.2f} tok/s) -> {ans[:80]!r}")

with open(ANSWERS_CSV, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

avg_lat = sum(float(r["latency_s"]) for r in rows) / len(rows)
valid_tps = [float(r["tokens_per_sec"]) for r in rows if float(r["tokens_per_sec"]) > 0]
avg_tps = sum(valid_tps) / len(valid_tps) if valid_tps else 0.0
print(f"\nDone! Saved to {ANSWERS_CSV}")
print(f"Average latency: {avg_lat:.2f}s | Average speed: {avg_tps:.2f} tokens/s")
