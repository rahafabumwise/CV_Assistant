"""Phase 3, Part B: repeat the Part A QLoRA run with Unsloth, measure it, and answer the 30 tests.

    python train_unsloth.py --smoke        # 60-step test run -> results/phase3/unsloth_smoke/ (never the final numbers)
    python train_unsloth.py                # the real run      -> results/phase3/unsloth/
    python train_unsloth.py --push_to_hub  # also upload the adapter to phase3.hub.unsloth_repo (private)

Everything that must match the Part A QLoRA run comes from config.yaml (`phase3:` block):
model, data split, chat template, answer-only loss, LoRA rank/alpha/dropout/targets, 4-bit
settings, learning rate, warmup, batch size, epochs, optimizer, scheduler, seed, max length,
steps, evaluation frequency and best-checkpoint rule. This script only changes HOW the same
recipe is executed (Unsloth's kernels), which is exactly what Part B measures.

Measurement boundaries (the same procedure must be used for the corrected Part A runs):
  window 1 "load"     : reset peak -> load 4-bit model + attach LoRA -> read peak
  window 2 "training" : reset peak -> trainer.train() (incl. evaluation, checkpoint saving and
                        loading the best checkpoint, as in Part A) -> read peak
  whole-run peak      : max(window 1 peak, window 2 peak)
  time                : wall-clock of trainer.train() only, with torch.cuda.synchronize() on both ends
Each run is a separate Python process, so no memory is left over from an earlier run.

Outputs (results/phase3/unsloth/, small, committed to Git):
  training_config.json  environment, versions, settings, data hashes, 4-bit check, mask check
  memory_estimate.json  written BEFORE training
  cost_metrics.json     parameters, memory, time, steps, losses, best checkpoint, adapter size
  training_history.csv, training_loss.png, validation_loss.png
  test_predictions.csv  30 answers + empty grading columns
  run_log.txt           everything printed
Large files (NOT in Git): <phase3.outputs.work_dir>/unsloth/{checkpoints,adapter}
"""
from __future__ import annotations

# Unsloth must be imported before transformers / peft so its patches are applied.
import sys
import traceback

try:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    UNSLOTH_IMPORT_ERROR = None
except Exception:  # keep the error so it can be written to the results (professor's install exception)
    UNSLOTH_IMPORT_ERROR = traceback.format_exc()

import json
import shutil
import time
from pathlib import Path

import torch

from src.config import base_arg_parser, load_config
from src.data import sft_collate
from src import phase3 as p3h


class Tee:
    """Print to the screen and to run_log.txt at the same time."""

    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *args):
        text = " ".join(str(a) for a in args)
        print(text, flush=True)
        self.f.write(text + "\n")
        self.f.flush()


def main():
    parser = base_arg_parser(__doc__)
    parser.add_argument("--smoke", action="store_true", help="short test run; separate output folders")
    parser.add_argument("--smoke_steps", type=int, default=None, help="default: phase3.unsloth.smoke_test_steps")
    parser.add_argument("--skip_test_answers", action="store_true", help="do not answer the 30 test questions")
    parser.add_argument("--push_to_hub", action="store_true", help="upload the adapter to phase3.hub.unsloth_repo")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing an existing final result")
    parser.add_argument("--allow_non_t4", action="store_true", help="run on a GPU other than a Tesla T4")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    P = cfg["phase3"]
    T = P["training"]
    run = "unsloth_smoke" if args.smoke else "unsloth"
    res = p3h.results_dir(cfg, run)
    work = p3h.work_dir(cfg, run)
    log = Tee(res / "run_log.txt")
    status = "smoke_test" if args.smoke else P["part_a_config_status"]

    # ------------------------------------------------------------------ 0. Unsloth import
    if UNSLOTH_IMPORT_ERROR:
        p3h.write_json(res / "unsloth_install_error.json", {
            "error": UNSLOTH_IMPORT_ERROR, "versions": p3h.library_versions(), "gpu": p3h.gpu_info()})
        log(UNSLOTH_IMPORT_ERROR)
        log(f"Unsloth could not be imported. Details saved to {res / 'unsloth_install_error.json'} "
            "(include them in the report, as the professor allows).")
        sys.exit(2)
    if not args.smoke and (res / "cost_metrics.json").exists() and not args.overwrite:
        sys.exit(f"{res / 'cost_metrics.json'} already exists. Use --overwrite to replace the final run.")

    from transformers import AutoConfig, AutoTokenizer, Trainer, TrainingArguments, set_seed

    # ------------------------------------------------------------------ 1. environment
    gpu = p3h.gpu_info()
    versions = p3h.library_versions()
    log("GPU:", json.dumps(gpu))
    log("Versions:", json.dumps(versions))
    if not gpu["cuda_available"]:
        sys.exit("No CUDA GPU. In Colab: Runtime -> Change runtime type -> T4 GPU.")
    if "T4" not in gpu["gpu_name"] and not args.allow_non_t4:
        sys.exit(f"Expected a Tesla T4 (the Part A GPU), got {gpu['gpu_name']}. Use --allow_non_t4 to continue.")
    if T["bf16"] or not T["fp16"]:
        sys.exit("Part A trained with fp16 on a T4. Keep phase3.training.fp16=true, bf16=false.")
    set_seed(cfg["seed"])

    # ------------------------------------------------------------------ 2. data (identical to Part A)
    train_rows, val_rows, tests = p3h.load_phase3_data(cfg)
    leak = p3h.leakage_report(cfg, train_rows, val_rows, tests)
    log(f"Data: {len(train_rows)} train / {len(val_rows)} validation / {len(tests)} test questions; "
        f"exact test overlaps 0, shared 8-word sequences {len(leak['shared_8gram_rows'])}")

    # The reference tokenizer is the plain Hugging Face one, as in Part A. Training ids and prompts
    # are built with it, so a tokenizer tweak inside Unsloth cannot change the data.
    tokenizer = AutoTokenizer.from_pretrained(P["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds = p3h.QwenSFTDataset(train_rows, tokenizer, P["max_length"], P["enable_thinking"])
    val_ds = p3h.QwenSFTDataset(val_rows, tokenizer, P["max_length"], P["enable_thinking"])
    collate = sft_collate(tokenizer.pad_token_id)
    mask_check = p3h.verify_loss_mask(train_ds, train_rows, tokenizer, collate)
    p3h.verify_loss_mask(val_ds, val_rows, tokenizer, collate)
    log("Loss-mask check passed:", json.dumps({k: v for k, v in mask_check.items() if k != "examples"}))
    for ex in mask_check["examples"][:2]:
        log(f"  [{ex['id']}] NO LOSS: {ex['masked_prompt_text (no loss)']!r}")
        log(f"  [{ex['id']}] LOSS   : {ex['supervised_text (loss)']!r}")

    # ------------------------------------------------------------------ 3. memory estimate (before training)
    model_config = AutoConfig.from_pretrained(P["base_model"])
    estimate = p3h.estimate_training_memory(model_config, P["lora"], mask_check["max_length_seen"],
                                            T["per_device_train_batch_size"],
                                            P["quantization"]["bnb_4bit_use_double_quant"])
    p3h.write_json(res / "memory_estimate.json", {"written_before_training": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                  **estimate})
    log("Memory estimate (GiB):", json.dumps(estimate["parts"]),
        "total", estimate["estimated_peak_allocated_gib_embeddings_fp16"],
        "(fp32 embeddings:", estimate["estimated_peak_allocated_gib_embeddings_fp32"], ")")

    # ------------------------------------------------------------------ 4. window 1: load
    mem_before_load = p3h.reset_gpu_peak()
    log(f"GPU memory allocated before loading the model: {mem_before_load:.3f} GiB")
    try:
        model, unsloth_tokenizer = FastLanguageModel.from_pretrained(
            model_name=P["base_model"],
            max_seq_length=P["max_length"],
            dtype=torch.float16,                        # T4: fp16 compute, as in Part A
            load_in_4bit=P["quantization"]["load_in_4bit"],
            use_exact_model_name=P["unsloth"]["use_exact_model_name"],
        )
    except TypeError as e:
        sys.exit(f"This Unsloth version does not accept an argument we need ({e}). "
                 "Install the pinned version from the notebook.")
    quant = p3h.inspect_4bit_model(model, P["quantization"], P["lora"]["target_modules"],
                                   model_config.num_hidden_layers)
    quant["loaded_repo"] = getattr(model.config, "_name_or_path", None)
    log("4-bit check:", json.dumps(quant, default=str))
    if not quant["matches_config"]:
        sys.exit("Unsloth's 4-bit model does NOT match the Part A QLoRA settings: " + "; ".join(quant["problems"]))

    model = FastLanguageModel.get_peft_model(
        model,
        r=P["lora"]["r"],
        lora_alpha=P["lora"]["lora_alpha"],
        lora_dropout=P["lora"]["lora_dropout"],         # kept at 0.05 for a fair comparison
        bias=P["lora"]["bias"],
        target_modules=P["lora"]["target_modules"],
        use_gradient_checkpointing=P["unsloth"]["use_gradient_checkpointing"],
        random_state=cfg["seed"],
        max_seq_length=P["max_length"],
    )
    load_window = p3h.read_gpu_peak()
    log(f"After loading + LoRA: allocated {load_window['allocated_now_gib']:.3f} GiB, "
        f"peak {load_window['peak_allocated_gib']:.3f} GiB")

    params = p3h.count_parameters(model)
    params["expected_trainable_parameters"] = p3h.expected_lora_parameters(model_config, P["lora"])
    model.print_trainable_parameters()
    if params["trainable_parameters"] != params["expected_trainable_parameters"]:
        sys.exit(f"Trainable parameters {params['trainable_parameters']} != expected "
                 f"{params['expected_trainable_parameters']}: the adapter is not the Part A adapter.")

    # Does Unsloth's tokenizer produce the same ids? (Information only: we train with the reference ids.)
    try:
        same_ids = sum(p3h.as_ids(unsloth_tokenizer.apply_chat_template(
            p3h.chat_messages(r["question"], r["answer"]), tokenize=True, enable_thinking=P["enable_thinking"]))
            == it["input_ids"] for r, it in zip(train_rows, train_ds.items))
    except Exception as e:  # information only
        same_ids = f"not checked ({type(e).__name__})"
    tok_check = {"identical_input_ids": f"{same_ids}/{len(train_rows)}",
                 "reference_pad_token": tokenizer.pad_token, "unsloth_pad_token": unsloth_tokenizer.pad_token,
                 "reference_eos_token": tokenizer.eos_token, "unsloth_eos_token": unsloth_tokenizer.eos_token,
                 "used_for_training": "reference Hugging Face tokenizer (same as Part A)"}
    log("Tokenizer check:", json.dumps(tok_check))

    # ------------------------------------------------------------------ 5. trainer (Part A arguments)
    max_steps = (args.smoke_steps or P["unsloth"]["smoke_test_steps"]) if args.smoke else -1
    targs = TrainingArguments(
        output_dir=str(work / "checkpoints"),
        num_train_epochs=T["num_train_epochs"],
        max_steps=max_steps,
        per_device_train_batch_size=T["per_device_train_batch_size"],
        per_device_eval_batch_size=T["per_device_eval_batch_size"],
        gradient_accumulation_steps=T["gradient_accumulation_steps"],
        learning_rate=T["learning_rate"],
        weight_decay=T["weight_decay"],
        warmup_ratio=T["warmup_ratio"],
        lr_scheduler_type=T["lr_scheduler_type"],
        max_grad_norm=T["max_grad_norm"],
        optim=T["optim"],
        fp16=T["fp16"],
        bf16=T["bf16"],
        logging_steps=T["logging_steps"],
        eval_strategy=T["eval_strategy"],
        save_strategy=T["save_strategy"],
        **({"eval_steps": T["eval_steps"], "save_steps": T["eval_steps"]} if T["eval_strategy"] == "steps" else {}),
        save_total_limit=T["save_total_limit"],
        load_best_model_at_end=True,                    # keep the lowest validation loss, as in Part A
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # Gradient checkpointing is switched on by Unsloth (get_peft_model above); turning on the
        # Hugging Face version here as well would replace Unsloth's.
        gradient_checkpointing=False,
        prediction_loss_only=True,                      # = Part A's behaviour (no compute_metrics)
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collate, processing_class=tokenizer)

    # ------------------------------------------------------------------ 6. window 2: training
    p3h.reset_gpu_peak()
    t0 = time.perf_counter()
    train_result = trainer.train()
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t0
    train_window = p3h.read_gpu_peak()
    log(f"Training finished in {train_seconds:.1f} s; peak allocated {train_window['peak_allocated_gib']:.3f} GiB")

    state = trainer.state
    steps_expected = max_steps if args.smoke else T["expected_optimizer_steps"]
    computed = p3h.expected_steps(len(train_ds), T)
    if not args.smoke and not (state.global_step == steps_expected == computed):
        sys.exit(f"Optimizer steps: ran {state.global_step}, config says {steps_expected}, "
                 f"data+settings give {computed}. The runs would not be comparable.")

    # ------------------------------------------------------------------ 7. best checkpoint -> final adapter
    best_ckpt = state.best_model_checkpoint
    best_loss = state.best_metric
    if best_ckpt is None:
        sys.exit("No checkpoint was evaluated (a smoke test shorter than one epoch?). Use more steps.")
    rows = p3h.history_rows(state.log_history)      # before the extra evaluate() below
    best_step = int(Path(best_ckpt).name.split("-")[-1]) if best_ckpt else None
    adapter_dir = work / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    adapter_dir.mkdir(parents=True)
    for f in Path(best_ckpt).iterdir():                 # copy the selected checkpoint's adapter as-is
        if f.name.startswith("adapter_") or f.name == "README.md":
            shutil.copy2(f, adapter_dir / f.name)
    tokenizer.save_pretrained(adapter_dir)
    # Check: the in-memory model (best checkpoint reloaded by the Trainer) reproduces the best loss.
    recheck = trainer.evaluate()["eval_loss"]
    log(f"Best checkpoint {best_ckpt} (step {best_step}), validation loss {best_loss:.4f}; "
        f"re-evaluated after reload: {recheck:.4f}")

    p3h.write_csv(res / "training_history.csv", rows,
                  ["step", "epoch", "train_loss", "eval_loss", "learning_rate", "grad_norm"])
    p3h.plot_history(rows, res, "QLoRA with Unsloth" + (" (smoke test)" if args.smoke else ""), best_step)

    # ------------------------------------------------------------------ 8. record everything
    settings = p3h.settings_fingerprint(P, cfg["seed"])
    training_config = {
        "run": run, "status": status, "method": "QLoRA with Unsloth", "base_model": P["base_model"],
        "gpu": gpu, "versions": versions, "settings_fingerprint": settings,
        "trainer_arguments": {k: v for k, v in targs.to_dict().items()
                              if k in ("num_train_epochs", "max_steps", "per_device_train_batch_size",
                                       "per_device_eval_batch_size", "gradient_accumulation_steps",
                                       "learning_rate", "weight_decay", "warmup_ratio", "lr_scheduler_type",
                                       "max_grad_norm", "optim", "fp16", "bf16", "logging_steps", "eval_strategy",
                                       "save_strategy", "save_total_limit", "load_best_model_at_end",
                                       "metric_for_best_model", "seed", "data_seed", "gradient_checkpointing")},
        "unsloth_settings": {**P["unsloth"], "dtype": "float16", "max_seq_length": P["max_length"],
                             "fused_lora_dropout": _fused_dropout_flag()},
        "lora": P["lora"], "quantization_config_expected": P["quantization"], "quantization_check": quant,
        "data": p3h.data_fingerprint(cfg), "leakage_check": leak, "loss_mask_check": mask_check,
        "tokenizer_check": tok_check,
        "generation": {**cfg["generation"], "enable_thinking": P["enable_thinking"],
                       "chat_template": "native Qwen3 (tokenizer.apply_chat_template)"},
        "known_differences_from_part_a": [
            "Execution engine: Unsloth's patched model code and fused LoRA kernels instead of plain transformers+PEFT.",
            "Gradient checkpointing: Unsloth's method (use_gradient_checkpointing='unsloth') instead of the "
            "Hugging Face one, unless phase3.unsloth.use_gradient_checkpointing is set to true.",
            "No prepare_model_for_kbit_training(): Unsloth prepares the 4-bit model itself (it does not upcast "
            "the embedding matrix to fp32 the way PEFT's helper does).",
            "LoRA dropout masks come from a different random-number sequence (fused kernel), so individual "
            "steps are not bit-identical even with the same seed.",
            "LoRA weights are initialised by Unsloth with random_state=seed instead of PEFT under set_seed(seed).",
        ],
    }
    p3h.write_json(res / "training_config.json", training_config)

    cost = {
        "run": run, "status": status, "method": "QLoRA with Unsloth", "base_model": P["base_model"],
        "gpu_name": gpu["gpu_name"], "gpu_total_memory_gib": gpu["total_memory_gib"],
        "versions": {k: versions.get(k) for k in ("torch", "transformers", "peft", "bitsandbytes", "unsloth",
                                                  "unsloth_zoo", "accelerate")},
        **params,
        "measurement": {
            "procedure": "separate process; reset_peak_memory_stats() + synchronize() at the start of each window",
            "mem_before_load_gib": round(mem_before_load, 4),
            "model_loaded_allocated_gib": round(load_window["allocated_now_gib"], 4),
            "peak_allocated_load_gib": round(load_window["peak_allocated_gib"], 4),
            "peak_allocated_training_gib": round(train_window["peak_allocated_gib"], 4),
            "peak_reserved_training_gib": round(train_window["peak_reserved_gib"], 4),
            "peak_allocated_whole_run_gib": round(max(load_window["peak_allocated_gib"],
                                                      train_window["peak_allocated_gib"]), 4),
        },
        "measurement_clean": mem_before_load < 0.05,
        "memory_estimate_gib": {"embeddings_fp16": estimate["estimated_peak_allocated_gib_embeddings_fp16"],
                                "embeddings_fp32": estimate["estimated_peak_allocated_gib_embeddings_fp32"]},
        "estimate_minus_measured_training_peak_gib": round(
            estimate["estimated_peak_allocated_gib_embeddings_fp16"] - train_window["peak_allocated_gib"], 4),
        "training_seconds": round(train_seconds, 2), "training_minutes": round(train_seconds / 60, 2),
        "trainer_train_runtime_s": train_result.metrics.get("train_runtime"),
        "optimizer_steps": state.global_step, "expected_optimizer_steps": steps_expected,
        "final_train_loss_reported_by_trainer": train_result.metrics.get("train_loss"),
        "validation_losses": [{"step": r["step"], "epoch": r["epoch"], "eval_loss": r["eval_loss"]}
                              for r in rows if r["eval_loss"] != ""],
        "best_validation_loss": best_loss, "best_checkpoint": Path(best_ckpt).name if best_ckpt else None,
        "best_step": best_step, "re_evaluated_best_validation_loss": recheck,
        "adapter_files_mb": round(p3h.adapter_files_size_mb(adapter_dir), 3),
        "adapter_folder_mb": round(p3h.folder_size_mb(adapter_dir), 3),
        "adapter_local_path": str(adapter_dir),
        "settings_fingerprint": settings,
        "quality": "fill in from graded test_predictions.csv (python -m src.phase3_compare)",
    }
    p3h.write_json(res / "cost_metrics.json", cost)
    p3h.write_json(adapter_dir / "training_config.json", training_config)
    log(json.dumps({k: cost[k] for k in ("trainable_parameters", "total_parameters_logical", "trainable_percent",
                                         "training_seconds", "optimizer_steps", "best_validation_loss",
                                         "best_checkpoint", "adapter_files_mb")}, indent=1))
    log(json.dumps(cost["measurement"], indent=1))

    # ------------------------------------------------------------------ 9. answer the test questions
    if not args.skip_test_answers:
        FastLanguageModel.for_inference(model)
        ids = ["1", "16", "28"] if args.smoke else None   # smoke test: 2 normal + 1 refusal question
        log("Answering test questions (greedy, max_new_tokens "
            f"{cfg['generation']['max_new_tokens']}, thinking off)...")
        preds = p3h.answer_tests(model, tokenizer, tests, cfg["generation"], P["enable_thinking"], ids, log)
        p3h.write_csv(res / "test_predictions.csv", preds, p3h.PREDICTION_FIELDS)
        p3h.write_json(res / "test_generation_settings.json", {
            **cfg["generation"], "enable_thinking": P["enable_thinking"], "prompt": "native Qwen3 chat template, "
            "user turn only, add_generation_prompt=True", "stop": "<|im_end|> (tokenizer.eos_token_id)",
            "model": "best Unsloth checkpoint on the 4-bit base, FastLanguageModel.for_inference()",
            "hit_max_new_tokens": sum(r["hit_max_new_tokens"] for r in preds), "questions": len(preds)})
        log(f"Saved {len(preds)} answers to {res / 'test_predictions.csv'}")

    # ------------------------------------------------------------------ 10. backup + optional upload
    backup = p3h.backup_to_drive(cfg, res, run)
    if backup:
        shutil.copytree(adapter_dir, backup / "adapter", dirs_exist_ok=True)
        log(f"Backed up results and adapter to {backup}")
    if args.push_to_hub and not args.smoke:
        from huggingface_hub import HfApi
        api = HfApi(token=p3h.get_hf_token())
        repo = P["hub"]["unsloth_repo"]
        api.create_repo(repo, private=True, exist_ok=True)
        if not api.model_info(repo).private:
            sys.exit(f"{repo} is public. Make it private on the Hub before uploading.")
        api.upload_folder(folder_path=str(adapter_dir), repo_id=repo,
                          commit_message="Part B: QLoRA adapter trained with Unsloth (best validation loss)")
        log(f"Uploaded adapter to https://huggingface.co/{repo} (private)")
    log("Done.")


def _fused_dropout_flag():
    try:
        from unsloth.kernels import fast_lora
        return bool(getattr(fast_lora, "FUSED_LORA_DROPOUT", False))
    except Exception:
        return None


if __name__ == "__main__":
    main()
