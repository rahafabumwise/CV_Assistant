"""Shared Phase 3 helpers: data + answer-only masking, Qwen3 generation, measurements, files.

Used by train_unsloth.py (Part B) and merge_and_convert.py (Part C). The Part A owner can
import the same functions, so every run is measured and scored the same way.

Import rule: train_unsloth.py must import `unsloth` BEFORE transformers. This module
therefore imports transformers / peft only inside functions, never at the top.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .config import project_path
from .data import check_no_test_overlap, load_jsonl, load_test_questions

GIB = 1024 ** 3
PHASE3_ERROR_CATEGORIES = ["format", "missing_knowledge", "refusal_error", "forgetting", "memorization"]
PREDICTION_FIELDS = [
    "id", "question", "expected_answer", "should_refuse", "difficulty", "source",
    "model_answer", "raw_generation", "new_tokens", "hit_max_new_tokens", "latency_s",
    "grader1", "grader2", "final_score", "error_category", "note",
]


# ----------------------------------------------------------------------------- files
def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: the same encoding score.py uses, so Excel / Google Sheets open it correctly
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def folder_size_mb(folder: Path) -> float:
    return sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file()) / 1024 ** 2


def adapter_files_size_mb(folder: Path) -> float:
    """Same definition as the Part A notebook: adapter_model.* + adapter_config.json only."""
    files = [p for p in Path(folder).rglob("*")
             if p.is_file() and ("adapter_model" in p.name or "adapter_config" in p.name)]
    return sum(p.stat().st_size for p in files) / 1024 ** 2


def results_dir(cfg: dict, sub: str) -> Path:
    d = project_path(cfg["phase3"]["outputs"]["results_dir"]) / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def work_dir(cfg: dict, sub: str) -> Path:
    d = Path(cfg["phase3"]["outputs"]["work_dir"]) / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def backup_to_drive(cfg: dict, folder: Path, sub: str) -> Path | None:
    """Copy a small results folder to Google Drive if Drive is mounted (Colab disconnects lose /content)."""
    if not Path("/content/drive/MyDrive").exists():
        return None
    target = Path(cfg["phase3"]["outputs"]["drive_backup_dir"]) / sub
    shutil.copytree(folder, target, dirs_exist_ok=True)
    return target


# ----------------------------------------------------------------------------- data
def load_phase3_data(cfg: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """The exact Phase 2 split used by Part A (data/sft/train.jsonl, validation.jsonl) and the 30 tests."""
    d = cfg["phase3"]["data"]
    train = load_jsonl(cfg["paths"]["sft_train"])
    val = load_jsonl(cfg["paths"]["sft_validation"])
    tests = load_test_questions(cfg)          # adds should_refuse (source starts with UNANSWERABLE)
    assert len(train) == d["expected_train_examples"], f"train has {len(train)} rows"
    assert len(val) == d["expected_validation_examples"], f"validation has {len(val)} rows"
    assert len(tests) == d["expected_test_questions"], f"tests has {len(tests)} rows"
    assert all("question" in r and "answer" in r for r in train + val)
    ids_train, ids_val = {r["id"] for r in train}, {r["id"] for r in val}
    assert not ids_train & ids_val, f"Pairs in both train and validation: {sorted(ids_train & ids_val)[:5]}"
    return train, val, tests


def data_fingerprint(cfg: dict) -> dict:
    """SHA-256 of every data file, so anyone can check that two runs used identical data."""
    files = {k: cfg["paths"][k] for k in ("sft_train", "sft_validation", "test_questions")}
    return {k: {"path": v, "sha256": file_sha256(project_path(v))} for k, v in files.items()}


def leakage_report(cfg: dict, train: list[dict], val: list[dict], tests: list[dict]) -> dict:
    """Exact test-question matches always stop the run (src.data.check_no_test_overlap).
    Shared 8-word sequences stop it too unless phase3.data.fail_on_ngram_overlap is false."""
    warnings = check_no_test_overlap(train + val, tests)   # raises on exact matches
    if warnings and cfg["phase3"]["data"]["fail_on_ngram_overlap"]:
        raise ValueError("Possible test leakage (shared 8-word sequences):\n" + "\n".join(warnings))
    return {"exact_question_matches": 0, "shared_8gram_rows": warnings,
            "checked_rows": len(train) + len(val), "test_questions": len(tests)}


def chat_messages(question: str, answer: str | None = None) -> list[dict]:
    msgs = [{"role": "user", "content": question}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def as_ids(x) -> list[int]:
    """apply_chat_template(tokenize=True) returns a list in some versions and a BatchEncoding in others."""
    if isinstance(x, dict) or hasattr(x, "keys"):
        x = x["input_ids"]
    return list(x)


def prompt_text(tokenizer, question: str, enable_thinking: bool = False) -> str:
    """The exact prompt used for generation: native Qwen3 template, thinking off."""
    return tokenizer.apply_chat_template(chat_messages(question), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=enable_thinking)


class QwenSFTDataset(Dataset):
    """Same algorithm as QwenSFTDataset in the Part A notebook (do not change one without the other).

    full  = template(user + assistant)                      -> input_ids
    prompt = template(user, add_generation_prompt=True)     -> must be a prefix of full
    labels = -100 for every prompt token, real ids for the answer (+ <|im_end|> + newline).
    """

    def __init__(self, rows: list[dict], tokenizer, max_length: int, enable_thinking: bool = False):
        self.items, self.truncated = [], 0
        for row in rows:
            prompt_ids = as_ids(tokenizer.apply_chat_template(
                chat_messages(row["question"]), tokenize=True,
                add_generation_prompt=True, enable_thinking=enable_thinking))
            full_ids = as_ids(tokenizer.apply_chat_template(
                chat_messages(row["question"], row["answer"]), tokenize=True,
                add_generation_prompt=False, enable_thinking=enable_thinking))
            if full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError(f"{row.get('id')}: prompt is not a prefix of the full conversation; "
                                 "check the chat template / enable_thinking.")
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            if len(full_ids) > max_length:
                self.truncated += 1
                full_ids, labels = full_ids[:max_length], labels[:max_length]
            if all(x == -100 for x in labels):
                raise ValueError(f"{row.get('id')}: no answer tokens left after truncation.")
            self.items.append({"input_ids": full_ids, "labels": labels, "id": row.get("id", "")})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        return {"input_ids": item["input_ids"], "labels": item["labels"]}


def verify_loss_mask(dataset: QwenSFTDataset, rows: list[dict], tokenizer, collate, n_show: int = 3) -> dict:
    """Prove that only answer tokens (and no padding) count in the loss.

    1) For EVERY example: decoded supervised tokens == answer + end-of-turn marker.
    2) A padded batch of a short and a long example: padded positions have label -100 and mask 0.
    """
    end_marker = "<|im_end|>"
    mismatches, shown = [], []
    for item, row in zip(dataset.items, rows):
        sup = [t for t, l in zip(item["input_ids"], item["labels"]) if l != -100]
        sup_text = tokenizer.decode(sup, skip_special_tokens=False)
        expected = row["answer"].strip() + end_marker
        if sup_text.strip() != expected:
            mismatches.append({"id": row.get("id"), "supervised": sup_text, "expected": expected})
        if len(shown) < n_show:
            first = next(i for i, l in enumerate(item["labels"]) if l != -100)
            shown.append({
                "id": row.get("id"),
                "masked_prompt_text (no loss)": tokenizer.decode(item["input_ids"][:first], skip_special_tokens=False),
                "supervised_text (loss)": sup_text,
                "n_tokens": len(item["input_ids"]), "n_supervised": len(sup),
            })
    lengths = [len(x["input_ids"]) for x in dataset.items]
    short, long_ = lengths.index(min(lengths)), lengths.index(max(lengths))
    batch = collate([dataset[short], dataset[long_]])
    pad_positions = batch["attention_mask"] == 0
    padding_ok = bool((batch["labels"][pad_positions] == -100).all()) and bool(pad_positions.any())
    if mismatches:
        raise ValueError(f"{len(mismatches)} examples supervise the wrong tokens, e.g. {mismatches[0]}")
    if not padding_ok:
        raise ValueError("Padding positions are not masked out of the loss.")
    return {
        "examples_checked": len(dataset.items), "mismatches": 0,
        "supervised_tokens_total": sum(sum(l != -100 for l in x["labels"]) for x in dataset.items),
        "tokens_total": sum(lengths), "max_length_seen": max(lengths), "truncated": dataset.truncated,
        "padding_check": {"batch_ids": [dataset.items[short]["id"], dataset.items[long_]["id"]],
                          "padded_positions": int(pad_positions.sum()), "all_padded_labels_are_-100": padding_ok},
        "examples": shown,
    }


# ----------------------------------------------------------------------------- generation
@torch.no_grad()
def generate_answer(model, tokenizer, question: str, gen_cfg: dict, enable_thinking: bool = False) -> dict:
    """Same decoding as generate_one() in the Part A notebook: greedy, max_new_tokens from
    config.yaml `generation` (128, as in Phase 2), stop at <|im_end|>, strip any <think> block."""
    prompt = prompt_text(tokenizer, question, enable_thinking)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(**enc, do_sample=gen_cfg.get("do_sample", False), num_beams=gen_cfg.get("num_beams", 1),
                         max_new_tokens=gen_cfg.get("max_new_tokens", 128),
                         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    new = out[0, enc["input_ids"].shape[1]:]
    raw = tokenizer.decode(new, skip_special_tokens=False)
    answer = raw
    for stop in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
        answer = answer.split(stop)[0]
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    stopped = tokenizer.eos_token_id in new.tolist()
    return {"model_answer": answer, "raw_generation": raw, "new_tokens": int(new.shape[0]),
            "hit_max_new_tokens": int(not stopped), "latency_s": round(secs, 3),
            "new_token_ids": new.tolist()}


def answer_tests(model, tokenizer, tests: list[dict], gen_cfg: dict, enable_thinking=False, ids=None,
                 log=print) -> list[dict]:
    rows = []
    for t in tests:
        if ids is not None and str(t["id"]) not in {str(i) for i in ids}:
            continue
        g = generate_answer(model, tokenizer, t["question"], gen_cfg, enable_thinking)
        rows.append({
            "id": t["id"], "question": t["question"], "expected_answer": t["expected_answer"],
            "should_refuse": int(t["should_refuse"]), "difficulty": t.get("difficulty", ""),
            "source": t.get("source", ""), **{k: v for k, v in g.items() if k != "new_token_ids"},
            "grader1": "", "grader2": "", "final_score": "", "error_category": "", "note": "",
            "_token_ids": g["new_token_ids"],
        })
        log(f"  [{t['id']:>2}] {g['latency_s']:5.2f}s {g['new_tokens']:3d} tok  {g['model_answer'][:90]!r}")
    return rows


# ----------------------------------------------------------------------------- parameters
def count_parameters(peft_model) -> dict:
    """Logical parameter counts. PEFT's get_nb_trainable_parameters() counts each packed 4-bit
    weight as the number of ORIGINAL parameters (a Params4bit tensor stores 2 weights per byte,
    so its .numel() is half the real count). The 'physical' numbers are shown only for comparison."""
    trainable, total = peft_model.get_nb_trainable_parameters()
    physical_total = sum(p.numel() for p in peft_model.parameters())
    return {"trainable_parameters": int(trainable), "total_parameters_logical": int(total),
            "trainable_percent": 100 * trainable / total,
            "total_parameters_physical_numel": int(physical_total),
            "note": "logical = PEFT get_nb_trainable_parameters(); physical numel undercounts packed 4-bit weights"}


def _dims(model_config) -> dict:
    c = model_config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return {"H": c.hidden_size, "I": c.intermediate_size, "L": c.num_hidden_layers, "V": c.vocab_size,
            "q": c.num_attention_heads * hd, "kv": c.num_key_value_heads * hd,
            "tied": bool(getattr(c, "tie_word_embeddings", False))}


def module_shapes(model_config) -> dict:
    d = _dims(model_config)
    return {"q_proj": (d["H"], d["q"]), "k_proj": (d["H"], d["kv"]), "v_proj": (d["H"], d["kv"]),
            "o_proj": (d["q"], d["H"]), "gate_proj": (d["H"], d["I"]), "up_proj": (d["H"], d["I"]),
            "down_proj": (d["I"], d["H"])}


def expected_lora_parameters(model_config, lora_cfg: dict) -> int:
    """r * (in + out) for every targeted projection in every decoder layer."""
    shapes = module_shapes(model_config)
    per_layer = sum(lora_cfg["r"] * (i + o) for name, (i, o) in shapes.items() if name in lora_cfg["target_modules"])
    return per_layer * _dims(model_config)["L"]


# ----------------------------------------------------------------------------- 4-bit check
def inspect_4bit_model(model, q_cfg: dict, target_modules: list[str], num_layers: int) -> dict:
    """Check, on the loaded model, what 4-bit settings were REALLY applied (before LoRA is attached).
    Works for a bitsandbytes model loaded by transformers (Part A) or by Unsloth (Part B)."""
    import bitsandbytes as bnb
    qc = getattr(model.config, "quantization_config", None)
    qc = qc.to_dict() if hasattr(qc, "to_dict") else (dict(qc) if qc else {})
    four_bit, plain, states = [], [], set()
    for name, m in model.named_modules():
        if isinstance(m, bnb.nn.Linear4bit):
            four_bit.append(name)
            s = m.weight.quant_state
            states.add((s.quant_type, bool(getattr(s, "nested", False)), int(s.blocksize),
                        str(m.compute_dtype).replace("torch.", ""), str(s.dtype).replace("torch.", "")))
        elif isinstance(m, torch.nn.Linear):
            plain.append(name)
    expected = num_layers * len(target_modules)
    targets_4bit = [n for n in four_bit if n.split(".")[-1] in target_modules]
    report = {
        "config_quantization_config": {k: qc.get(k) for k in (
            "load_in_4bit", "bnb_4bit_quant_type", "bnb_4bit_use_double_quant", "bnb_4bit_compute_dtype",
            "bnb_4bit_quant_storage", "llm_int8_skip_modules")},
        "linear4bit_modules": len(four_bit), "targeted_linear4bit_modules": len(targets_4bit),
        "expected_targeted_linear4bit_modules": expected,
        "unquantized_linear_modules": plain,
        "observed_quant_states": [dict(zip(("quant_type", "double_quant", "blocksize", "compute_dtype",
                                            "original_dtype"), s)) for s in sorted(states)],
    }
    problems = []
    if len(targets_4bit) != expected:
        problems.append(f"{len(targets_4bit)} of {expected} target projections are 4-bit")
    if any(n.split(".")[-1] != "lm_head" for n in plain):
        problems.append(f"unexpected unquantized Linear layers: {[n for n in plain if not n.endswith('lm_head')][:5]}")
    want = (q_cfg["bnb_4bit_quant_type"], bool(q_cfg["bnb_4bit_use_double_quant"]), 64,
            q_cfg["bnb_4bit_compute_dtype"])
    for s in states:
        if (s[0], s[1], s[2], s[3]) != want:
            problems.append(f"quant state {s} differs from config (quant_type, double_quant, blocksize, compute) {want}")
    report["matches_config"] = not problems
    report["problems"] = problems
    return report


# ----------------------------------------------------------------------------- GPU memory
def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return {"cuda_available": True, "gpu_name": p.name, "total_memory_gib": round(p.total_memory / GIB, 3),
            "free_memory_gib_at_start": round(free / GIB, 3), "compute_capability": f"{p.major}.{p.minor}",
            "cuda_version_torch": torch.version.cuda,
            "bf16_supported": bool(torch.cuda.is_bf16_supported())}


def reset_gpu_peak() -> float:
    """Start a measurement window: finish pending GPU work, then reset the peak counters.
    Returns the memory already allocated (should be ~0 GiB before the model is loaded)."""
    import gc
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated() / GIB


def read_gpu_peak() -> dict:
    """End a measurement window."""
    torch.cuda.synchronize()
    return {"allocated_now_gib": torch.cuda.memory_allocated() / GIB,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB}


MEMORY_ASSUMPTIONS = [
    "4-bit NF4 weights: 0.5 byte per parameter in the 7 projection types of every decoder layer.",
    "Quantization constants: one absmax per 64 weights; fp32 (4 B) without double quantization, or 8-bit (1 B) "
    "plus one fp32 value per 256 absmax values with double quantization.",
    "The embedding matrix (tied with lm_head in Qwen3-1.7B) is not quantized: fp16 (2 B per parameter), or fp32 "
    "(4 B) if prepare_model_for_kbit_training() upcasts it, as in the standard PEFT QLoRA recipe.",
    "LoRA parameters are trained in fp32: weight 4 B + gradient 4 B + AdamW m and v 8 B = 16 B per parameter.",
    "Activations with gradient checkpointing: one saved fp16 hidden state per layer, one layer recomputed at a "
    "time, LoRA intermediate outputs, and the logits (fp16 output + fp32 copy for the loss + fp32 gradient).",
    "Sequence length = the longest formatted training example (batch size 1), i.e. the worst step.",
    "Not included: CUDA context (~0.3-0.5 GiB, not counted by torch.cuda.memory_allocated), allocator "
    "fragmentation, temporary dequantization buffers and kernel workspaces.",
]


def estimate_training_memory(model_config, lora_cfg: dict, seq_len: int, batch_size: int,
                             double_quant: bool = True) -> dict:
    """Memory estimate written BEFORE training. Every assumption is listed in MEMORY_ASSUMPTIONS."""
    d = _dims(model_config)
    shapes = module_shapes(model_config)
    linear = d["L"] * sum(i * o for i, o in shapes.values())
    embed = d["V"] * d["H"] * (1 if d["tied"] else 2)
    absmax_bytes = (linear / 64) * 1 + (linear / 64 / 256) * 4 if double_quant else (linear / 64) * 4
    lora = expected_lora_parameters(model_config, lora_cfg)
    T = seq_len * batch_size
    saved_hidden = d["L"] * T * d["H"] * 2
    one_layer = T * (6 * d["H"] + 3 * d["I"]) * 2 * 2          # forward + backward working set of one layer
    logits = T * d["V"] * (2 + 4 + 4)
    lora_acts = d["L"] * T * lora_cfg["r"] * len(lora_cfg["target_modules"]) * 4
    parts = {
        "weights_4bit_gib": linear * 0.5 / GIB,
        "quant_constants_gib": absmax_bytes / GIB,
        "embeddings_fp16_gib": embed * 2 / GIB,
        "lora_weights_grads_adam_gib": lora * 16 / GIB,
        "activations_gib": (saved_hidden + one_layer + logits + lora_acts) / GIB,
    }
    total16 = sum(parts.values())
    return {
        "inputs": {"quantized_linear_parameters": linear, "embedding_parameters": embed,
                   "lora_parameters": lora, "tokens_per_step": T, "seq_len": seq_len, "batch_size": batch_size,
                   "double_quant": double_quant},
        "parts": {k: round(v, 4) for k, v in parts.items()},
        "estimated_peak_allocated_gib_embeddings_fp16": round(total16, 3),
        "estimated_peak_allocated_gib_embeddings_fp32": round(total16 + embed * 2 / GIB, 3),
        "estimated_weights_only_gib": round(parts["weights_4bit_gib"] + parts["quant_constants_gib"]
                                            + parts["embeddings_fp16_gib"], 3),
        "assumptions": MEMORY_ASSUMPTIONS,
    }


# ----------------------------------------------------------------------------- versions / settings
def library_versions() -> dict:
    import importlib.metadata as md
    import platform
    out = {"python": platform.python_version(), "torch": torch.__version__}
    for pkg in ("transformers", "peft", "accelerate", "bitsandbytes", "tokenizers", "trl", "unsloth",
                "unsloth_zoo", "xformers", "triton", "huggingface-hub", "safetensors", "datasets"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def settings_fingerprint(p3: dict, seed: int) -> dict:
    """The settings that must be identical between the QLoRA and Unsloth runs (compared automatically)."""
    t = p3["training"]
    return {
        "base_model": p3["base_model"], "seed": seed, "max_length": p3["max_length"],
        "enable_thinking": p3["enable_thinking"],
        "lora_r": p3["lora"]["r"], "lora_alpha": p3["lora"]["lora_alpha"], "lora_dropout": p3["lora"]["lora_dropout"],
        "target_modules": sorted(p3["lora"]["target_modules"]),
        "quant_type": p3["quantization"]["bnb_4bit_quant_type"],
        "double_quant": p3["quantization"]["bnb_4bit_use_double_quant"],
        "compute_dtype": p3["quantization"]["bnb_4bit_compute_dtype"],
        **{k: t[k] for k in ("num_train_epochs", "per_device_train_batch_size", "gradient_accumulation_steps",
                             "learning_rate", "weight_decay", "warmup_ratio", "lr_scheduler_type",
                             "max_grad_norm", "optim", "fp16", "eval_strategy", "expected_optimizer_steps")},
    }


def settings_fingerprint_from_part_a(training_config: dict, lora_config: dict, bnb_config, model_name: str,
                                     max_length: int, seed: int, enable_thinking: bool = False,
                                     expected_optimizer_steps: int | None = None) -> dict:
    """The same fingerprint, built from the dicts in the Part A notebook (TRAINING_CONFIG, LORA_CONFIG,
    bnb_config), so src.phase3_compare can check that QLoRA and Unsloth really used the same settings."""
    t = training_config
    return {
        "base_model": model_name, "seed": seed, "max_length": max_length, "enable_thinking": enable_thinking,
        "lora_r": lora_config["r"], "lora_alpha": lora_config["lora_alpha"], "lora_dropout": lora_config["lora_dropout"],
        "target_modules": sorted(lora_config["target_modules"]),
        "quant_type": bnb_config.bnb_4bit_quant_type, "double_quant": bnb_config.bnb_4bit_use_double_quant,
        "compute_dtype": str(bnb_config.bnb_4bit_compute_dtype).replace("torch.", ""),
        "num_train_epochs": t["num_train_epochs"], "per_device_train_batch_size": t["per_device_train_batch_size"],
        "gradient_accumulation_steps": t["gradient_accumulation_steps"], "learning_rate": t["learning_rate"],
        "weight_decay": t.get("weight_decay", 0.0), "warmup_ratio": t.get("warmup_ratio", 0.0),
        "lr_scheduler_type": t.get("lr_scheduler_type", "linear"), "max_grad_norm": t.get("max_grad_norm", 1.0),
        "optim": t.get("optim"), "fp16": t.get("fp16", False), "eval_strategy": t.get("eval_strategy"),
        "expected_optimizer_steps": expected_optimizer_steps,
    }


def expected_steps(n_train: int, t: dict) -> int:
    per_epoch = math.ceil(math.ceil(n_train / t["per_device_train_batch_size"]) / t["gradient_accumulation_steps"])
    return per_epoch * int(t["num_train_epochs"])


# ----------------------------------------------------------------------------- history / plots
def history_rows(log_history: list[dict]) -> list[dict]:
    rows = []
    for e in log_history:
        if "loss" in e or "eval_loss" in e:
            rows.append({"step": e.get("step"), "epoch": e.get("epoch"),
                         "train_loss": e.get("loss", ""), "eval_loss": e.get("eval_loss", ""),
                         "learning_rate": e.get("learning_rate", ""), "grad_norm": e.get("grad_norm", "")})
    return rows


def plot_history(rows: list[dict], out_dir: Path, title: str, best_step: int | None) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [(r["step"], r["train_loss"]) for r in rows if r["train_loss"] != ""]
    ev = [(r["step"], r["eval_loss"]) for r in rows if r["eval_loss"] != ""]
    paths = []
    for name, pts, label in (("training_loss.png", tr, "Training loss (logged every 10 steps)"),
                             ("validation_loss.png", ev, "Validation loss (end of each epoch)")):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=label)
        if name == "validation_loss.png" and best_step is not None:
            best = [p for p in ev if p[0] == best_step]
            if best:
                ax.scatter([best[0][0]], [best[0][1]], s=160, facecolors="none", edgecolors="green",
                           linewidths=2, label=f"Selected checkpoint (step {best_step})")
        ax.set(xlabel="Optimizer step", ylabel="Loss", title=f"{title}: {label.split(' (')[0].lower()}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = Path(out_dir) / name
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


# ----------------------------------------------------------------------------- Hugging Face auth
def get_hf_token() -> str | None:
    """HF_TOKEN from the environment, else from Colab Secrets. Never printed or written anywhere."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata  # type: ignore
        return userdata.get("HF_TOKEN")
    except Exception:
        return None  # falls back to a token saved by `huggingface-cli login` / notebook_login()
