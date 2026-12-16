"""Part B comparison table: standard QLoRA (Part A) vs QLoRA with Unsloth (Part B).

    python -m src.phase3_compare
    python -m src.phase3_compare --qlora results/phase3/qlora/cost_metrics.json \
                                 --qlora_predictions results/phase3/qlora/test_predictions.csv

Reads two cost_metrics.json files (same keys; the Part A owner writes hers with the snippet in
docs/PHASE3_PARTB_C.md) and, when graded, two test_predictions.csv files. Writes:
  results/phase3/comparison/qlora_vs_unsloth.csv   one row per measure, with the calculated savings
  results/phase3/comparison/qlora_vs_unsloth.md    the same table + fairness checks, for the report
  results/phase3/comparison/scoreboard_row_unsloth.md   the Unsloth row for SCOREBOARD.md

Nothing is estimated: a value that is missing (e.g. QLoRA not re-measured yet, answers not graded)
stays "pending" and every calculation that needs it stays empty.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, project_path
from .data import load_test_questions
from .phase3 import read_csv, write_csv

PENDING = "pending"


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None


def quality(pred_path: Path) -> dict:
    """Accuracy and refusal accuracy exactly as in Phase 2 (tests/README.md):
    accuracy = sum of final 0 / 0.5 / 1 scores / 30 * 100; refusal accuracy = refusal ids scored 1 / 3 * 100."""
    if not pred_path or not pred_path.exists():
        return {"status": "no predictions file"}
    rows = read_csv(pred_path)
    score_col = "final_score" if rows and "final_score" in rows[0] else next(
        (c for c in (rows[0] if rows else {}) if c.endswith("_human_score")), "final_score")
    refuse_ids = {str(t["id"]) for t in load_test_questions(load_config()) if t["should_refuse"]}
    for r in rows:
        r["final_score"] = str(r.get(score_col, "") or "").strip().replace("0.0", "0").replace("1.0", "1")
        r.setdefault("should_refuse", "1" if str(r.get("id")) in refuse_ids else "0")
    finals = [r["final_score"] for r in rows]
    if not rows or any(f not in ("0", "0.5", "1") for f in finals):
        return {"status": f"not graded ({sum(f in ('0', '0.5', '1') for f in finals)}/{len(rows)} final scores)"}
    scores = [float(f) for f in finals]
    refuse = [r for r in rows if r["should_refuse"] in ("1", "True", "true")]
    both = [r for r in rows if r.get("grader1", "").strip() and r.get("grader2", "").strip()]
    agree = sum(float(r["grader1"]) == float(r["grader2"]) for r in both)
    return {"status": "graded", "n": len(rows), "accuracy_pct": 100 * sum(scores) / len(scores),
            "refusal_accuracy_pct": 100 * sum(float(r["final_score"]) == 1 for r in refuse) / len(refuse) if refuse else None,
            "refusals_correct": f"{sum(float(r['final_score']) == 1 for r in refuse)}/{len(refuse)}",
            "grader_agreement_pct": 100 * agree / len(both) if both else None}


def normalize(d: dict | None) -> dict | None:
    """Accept both formats: train_unsloth.py's cost_metrics.json and the Part A notebook's
    (peak_gpu_memory / training_seconds_including_evaluation_and_checkpoint_overhead / ...)."""
    if d is None or "measurement" in d:
        return d
    peak = d.get("peak_gpu_memory", {})
    eff = d.get("effective_batch_size")
    out = dict(d)
    out["measurement"] = {
        # Part A resets the peak counter just before trainer.train(), i.e. the training window
        "peak_allocated_training_gib": peak.get("peak_allocated_gib"),
        "peak_reserved_training_gib": peak.get("peak_reserved_gib"),
    }
    out["training_seconds"] = d.get("training_seconds_including_evaluation_and_checkpoint_overhead",
                                    d.get("training_seconds"))
    out["total_parameters_logical"] = d.get("total_parameters")
    out["adapter_files_mb"] = d.get("adapter_files_size_mb")
    if out.get("best_checkpoint"):
        out["best_checkpoint"] = str(out["best_checkpoint"]).rstrip("/").split("/")[-1]
    out["settings_fingerprint"] = {
        "base_model": d.get("base_model"), "seed": d.get("seed"), "learning_rate": d.get("learning_rate"),
        "warmup_ratio": d.get("warmup_ratio"), "num_train_epochs": d.get("epochs"),
        "effective_batch_size": eff, "expected_optimizer_steps": d.get("optimizer_steps"),
    }
    out.setdefault("status", "final")
    out.setdefault("measurement_clean", True)   # Part A now checks < 0.05 GiB before loading
    return out


def common_fingerprint(f: dict) -> dict:
    """Reduce train_unsloth.py's fingerprint to the keys the Part A notebook records."""
    if "effective_batch_size" not in f and "per_device_train_batch_size" in f:
        f = {**f, "effective_batch_size": f["per_device_train_batch_size"] * f["gradient_accumulation_steps"]}
    return {k: f.get(k) for k in ("base_model", "seed", "learning_rate", "warmup_ratio", "num_train_epochs",
                                  "effective_batch_size", "expected_optimizer_steps")}


def get(d: dict | None, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def fmt(x, digits=3):
    if x is None or x == "":
        return PENDING
    return f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def main():
    cfg = load_config()
    base = project_path(cfg["phase3"]["outputs"]["results_dir"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qlora", default=str(base / "qlora" / "cost_metrics.json"))
    ap.add_argument("--unsloth", default=str(base / "unsloth" / "cost_metrics.json"))
    ap.add_argument("--qlora_predictions", default=str(base / "qlora" / "test_predictions.csv"))
    ap.add_argument("--unsloth_predictions", default=str(base / "unsloth" / "test_predictions.csv"))
    ap.add_argument("--out_dir", default=str(base / "comparison"))
    a = ap.parse_args()

    q, u = normalize(load_json(Path(a.qlora))), normalize(load_json(Path(a.unsloth)))
    if u is None:
        raise SystemExit(f"{a.unsloth} not found: run train_unsloth.py first.")
    qq, uq = quality(Path(a.qlora_predictions)), quality(Path(a.unsloth_predictions))

    def row(measure, qv, uv, kind, unit=""):
        r = {"measure": measure, "unit": unit, "qlora_standard": fmt(qv, 4) if isinstance(qv, float) else fmt(qv),
             "qlora_unsloth": fmt(uv, 4) if isinstance(uv, float) else fmt(uv),
             "difference_unsloth_minus_qlora": "", "saved_by_unsloth": "", "saved_percent": "", "speedup_x": ""}
        if isinstance(qv, (int, float)) and isinstance(uv, (int, float)) and not isinstance(qv, bool):
            both_int = isinstance(qv, int) and isinstance(uv, int)
            r["difference_unsloth_minus_qlora"] = f"{uv - qv:+d}" if both_int else f"{uv - qv:+.4f}"
            if kind in ("memory", "time") and qv:
                r["saved_by_unsloth"] = f"{qv - uv:+.4f}"          # negative = Unsloth used MORE
                r["saved_percent"] = f"{100 * (qv - uv) / qv:+.2f}"
            if kind == "time" and uv:
                r["speedup_x"] = f"{qv / uv:.3f}"                   # < 1 = Unsloth was SLOWER
        return r

    m = "measurement"
    rows = [
        row("Peak GPU memory, training window (max_memory_allocated)", get(q, m, "peak_allocated_training_gib"),
            get(u, m, "peak_allocated_training_gib"), "memory", "GiB"),
        row("Peak GPU memory, whole run (load + training)", get(q, m, "peak_allocated_whole_run_gib"),
            get(u, m, "peak_allocated_whole_run_gib"), "memory", "GiB"),
        row("Peak GPU memory reserved, training window", get(q, m, "peak_reserved_training_gib"),
            get(u, m, "peak_reserved_training_gib"), "memory", "GiB"),
        row("Model loaded (allocated after load + LoRA)", get(q, m, "model_loaded_allocated_gib"),
            get(u, m, "model_loaded_allocated_gib"), "memory", "GiB"),
        row("Training time (wall clock of trainer.train())", get(q, "training_seconds"),
            get(u, "training_seconds"), "time", "s"),
        row("Optimizer steps", get(q, "optimizer_steps"), get(u, "optimizer_steps"), "count"),
        row("Best validation loss", get(q, "best_validation_loss"), get(u, "best_validation_loss"), "loss"),
        row("Best checkpoint", get(q, "best_checkpoint"), get(u, "best_checkpoint"), "label"),
        row("Trainable parameters", get(q, "trainable_parameters"), get(u, "trainable_parameters"), "count"),
        row("Total parameters (logical)", get(q, "total_parameters_logical"), get(u, "total_parameters_logical"), "count"),
        row("Trainable %", get(q, "trainable_percent"), get(u, "trainable_percent"), "pct", "%"),
        row("Adapter files size", get(q, "adapter_files_mb"), get(u, "adapter_files_mb"), "size", "MB"),
        row("Accuracy (30 questions)", qq.get("accuracy_pct"), uq.get("accuracy_pct"), "pct", "%"),
        row("Refusal accuracy (ids 28-30)", qq.get("refusal_accuracy_pct"), uq.get("refusal_accuracy_pct"), "pct", "%"),
    ]

    # ---- fairness checks: same settings, same GPU, clean measurement, final status
    notes = []
    if q is None:
        notes.append("QLoRA (Part A) cost_metrics.json not available yet: every saving is pending. "
                     "Do NOT use the old 5.834 GiB peak; it included ~3.4 GiB left over from the LoRA run.")
    else:
        fq = common_fingerprint(q.get("settings_fingerprint", {}))
        fu = common_fingerprint(u.get("settings_fingerprint", {}))
        diff = {k: (fq.get(k), fu.get(k)) for k in sorted(set(fq) | set(fu)) if fq.get(k) != fu.get(k)}
        notes.append("Settings identical." if not diff else f"SETTINGS DIFFER (not a fair comparison): {diff}")
        if q.get("gpu_name") and u.get("gpu_name") and q.get("gpu_name") != u.get("gpu_name"):
            notes.append(f"Different GPUs: {q.get('gpu_name')} vs {u.get('gpu_name')}.")
        for name, d in (("QLoRA", q), ("Unsloth", u)):
            if not d.get("measurement_clean", False):
                notes.append(f"{name}: memory before loading was not ~0 GiB; peak memory is not an isolated measurement.")
            if d.get("status") != "final":
                notes.append(f"{name}: status is '{d.get('status')}', not final.")
    for name, qual in (("QLoRA", qq), ("Unsloth", uq)):
        if qual["status"] != "graded":
            notes.append(f"{name} answers: {qual['status']}; quality comparison pending.")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    write_csv(out / "qlora_vs_unsloth.csv", rows, fields)
    md = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    md += ["| " + " | ".join(str(r[f]) for f in fields) + " |" for r in rows]
    md += ["", "Sign convention: saved_by_unsloth > 0 means Unsloth used less memory / time; "
           "speedup_x < 1 means Unsloth was slower.", "", "Checks:"] + [f"- {n}" for n in notes]
    (out / "qlora_vs_unsloth.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    acc = f"{uq['accuracy_pct']:.1f}%" if uq.get("accuracy_pct") is not None else "pending grading"
    ref = (f"{uq['refusal_accuracy_pct']:.0f}% ({uq['refusals_correct']})"
           if uq.get("refusal_accuracy_pct") is not None else "pending grading")
    peak = get(u, m, "peak_allocated_whole_run_gib")
    sb = (f"| 3 | Larger model + SFT | QLoRA with Unsloth | {acc} | {ref} | "
          f"{peak:.2f} GiB | {u['training_seconds'] / 60:.1f} min |\n")
    (out / "scoreboard_row_unsloth.md").write_text(sb, encoding="utf-8")
    print("\n".join(md))
    print("\nScoreboard row:\n" + sb)


if __name__ == "__main__":
    main()
