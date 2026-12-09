# Phase 3 — Part B (Unsloth) and Part C Steps 1–2 (merge + GGUF): guide and hand-over

Owner of this work: the Part B / Part C member. Scope: **Part B** (QLoRA with Unsloth), **Part C Step 1** (merge the best
Part A adapter into the fp16 base model and verify it), **Part C Step 2** (Q4_K_M GGUF, private upload).
Not in scope: Part A training, Ollama / LM Studio deployment, the full Part D scoring and error analysis.

Contents: 1. Review of the Part A notebook · 2. Plan · 3. Files I own · 4. How the code meets each requirement ·
5. Running it (Colab) · 6. What depends on whom · 7. Measurement procedure for the corrected Part A runs ·
8. Grading the Unsloth answers and the scoreboard · 9. Hugging Face · 10. Checklist · 11. Hand-over · 12. Troubleshooting

---

## 1. Review of the Part A notebook (`phase3_partA_cleaned (3) (1).ipynb`)

Every value below was read from the notebook itself (cells `TRAINING_CONFIG`, `LORA_CONFIG`, `bnb_config`, the dataset
class and the generation function) and from the repository. These values are what `config.yaml → phase3:` contains.

| Setting | Part A value (verified) | Notes |
|---|---|---|
| Base model / tokenizer | `Qwen/Qwen3-1.7B`, its own tokenizer | pad `<\|endoftext\|>` (151643) ≠ eos `<\|im_end\|>` (151645): padding never hides the stop token |
| Data | `data/sft/train.jsonl` (301), `data/sft/validation.jsonl` (34) | JSONL with `question`, `answer` + metadata; split by task family in Phase 2 |
| Test questions | `tests/test_questions.csv` (30): `id, question, expected_answer, source, difficulty` | no refusal column: refusal = `source` starts with `UNANSWERABLE` → ids 28, 29, 30 (as in `src/data.py`) |
| Chat template | native Qwen3, `enable_thinking=False`, no system prompt | assistant turn starts with an empty `<think>\n\n</think>\n\n` block |
| Loss | answer only: prompt tokens `-100`; prompt must be a prefix of the full conversation | supervised = answer + `<|im_end|>` + `\n`; padding labels `-100` |
| Max length | 256 (longest formatted pair: 79 tokens, 0 truncated) | professor's Unsloth example uses 1024; 256 is kept for equality |
| LoRA | r 16, alpha 32, dropout 0.05, bias none, 7 targets (q,k,v,o,gate,up,down) | = `all-linear` for Qwen3 |
| 4-bit | NF4, compute fp16, **double quantization on** | Unsloth's own loader also uses NF4 + double quant (checked in code) |
| Optimizer / scheduler | `adamw_torch`, weight decay 0.01, max grad norm 1.0, linear schedule (Trainer default), warmup ratio 0.05 | |
| Batch | 1 per device × 8 accumulation = 8; eval batch 1 | |
| Learning rate / epochs | 1e-4, 3 epochs | |
| Steps | 38 per epoch, **114** total | best checkpoint for both runs: `checkpoint-76` (end of epoch 2) |
| Evaluation / saving | every epoch (= every 38 steps), `load_best_model_at_end`, `eval_loss`, keep 2 | |
| Precision / memory | fp16 AMP, gradient checkpointing (`use_reentrant=False`) | |
| Seed | 42 (`seed`, `data_seed`, `set_seed`) | |
| Generation | greedy, 1 beam, 128 new tokens, stop at eos, `<think>` removed | same 128 as Phase 2 `config.yaml → generation` |
| Phase 2 scoring | hand grading 1 / 0.5 / 0 by two graders, initial agreement, refusal accuracy over ids 28–30 | `score.py`, `tests/README.md` |

**Problems found (to share with the Part A owner; I did not change her work):**

1. **QLoRA memory is not isolated.** 3.416 GiB was still allocated after `del lora_trainer, lora_model` (no `gc.collect()`;
   the Trainer, optimizer and IPython keep references). The reported QLoRA peak (5.834 GiB allocated, 7.48 GiB reserved)
   therefore includes the LoRA leftovers. Fix: run LoRA and QLoRA in **separate runtimes** and use the procedure in §7.
2. **Wrong QLoRA parameter percentage.** Her own counter gives 17,432,576 / 1,033,364,480 = 1.687 %. A 4-bit weight is
   stored two values per byte, so `.numel()` counts half. PEFT's `print_trainable_parameters()` in the same cell shows the
   correct numbers: 17,432,576 / 1,738,007,552 = **1.0030 %**. Use `model.get_nb_trainable_parameters()`
   (`p3h.count_parameters`). I checked 17,432,576 analytically: 28 layers × r 16 × Σ(in+out) of the 7 projections.
3. **One more difference besides 4-bit loading.** QLoRA calls `prepare_model_for_kbit_training()`, which upcasts the
   unquantized parameters (mainly the 311 M-parameter embedding matrix) to fp32: about +0.58 GiB that LoRA does not have.
   This is the standard QLoRA recipe, but the rubric asks that the only difference is 4-bit loading, so it should be
   mentioned in the report.
4. **Hyperparameters differ from the professor's starting point** (lr 2e-4 → 1e-4, warmup 10 % → 5 %, effective batch
   16 → 8). Allowed ("start from these settings"), but the report should say why (they are the Phase 2 SFT values).
   I copied her values; I did not tune anything for Unsloth.
5. **Not saved yet:** the validation losses (the training table rendered as an HTML object), the loss curves, the test
   answers of the LoRA and QLoRA models (needed to choose the model to deploy), the adapters on the Hub (`push_to_hub`
   commented out), and `train_lora.py` (required by the professor's repository layout). Checkpoints are in `/content`
   only and disappear when Colab disconnects.
6. **Adapter size** is measured on `adapter_model*` + `adapter_config*` only (66.551 MB). The professor asks for the
   folder size. My scripts record both (`adapter_files_mb`, `adapter_folder_mb`).

---

## 2. Plan

| # | Step | Status / dependency |
|---|---|---|
| 1 | Shared settings in `config.yaml → phase3:`; helpers in `src/phase3.py` (reuse `src/config.py`, `src/data.py`) | done |
| 2 | `train_unsloth.py`: same data, mask, settings; 4-bit check; two measurement windows; best checkpoint; plots; 30 answers | done, run in Colab |
| 3 | `src/phase3_compare.py`: QLoRA vs Unsloth table that fills in when corrected Part A numbers exist | done |
| 4 | `merge_and_convert.py merge`: fp16 base + adapter → answers → merge → answers → save → reload → answers (+ 4-bit base) | done, needs the chosen adapter |
| 5 | `merge_and_convert.py convert`: llama.cpp F16 → Q4_K_M, read back, sizes, template check, optional CPU answer | done |
| 6 | `merge_and_convert.py upload`: private repo, size and privacy check | done, needs the final GGUF |
| 7 | Notebooks for both parts, README section, this guide | done |

Tested here (no GPU, no Hugging Face access in my sandbox): the data, mask and leakage checks on the real repository data
with a Qwen tokenizer rebuilt from llama.cpp's vocabulary file (its chat-template output and token ids match the Part A
notebook); the whole training script end to end on a tiny random Qwen3 model with plain PEFT standing in for Unsloth
(114 steps, best checkpoint, history, plots, 30 answers); the merge script on that model (answers 4/4 identical, logits
diff 0.002, standalone reload); the real llama.cpp conversion and Q4_K_M quantization (current commit) with all metadata
checks passing and a llama.cpp CPU answer; the upload logic against a fake Hub; the comparison table. **Not** tested here:
Unsloth itself, real GPU memory/time, Qwen3-1.7B weights, the real Hub. Those numbers only come from your Colab runs.

---

## 3. Files I own

```text
CV_Assistant/
├── train_unsloth.py                 NEW  Part B: QLoRA with Unsloth, measurements, test answers
├── merge_and_convert.py             NEW  Part C: merge + verify, GGUF F16 -> Q4_K_M, private upload
├── config.yaml                      EDIT Phase 2 settings unchanged; new `phase3:` block appended
├── .gitignore                       EDIT *.gguf, work folders, smoke results
├── src/
│   ├── phase3.py                    NEW  shared Phase 3 helpers (Part A can import them too)
│   └── phase3_compare.py            NEW  QLoRA vs Unsloth table
├── notebooks/
│   ├── phase3_partB_unsloth.ipynb   NEW
│   └── phase3_partC_merge_gguf.ipynb NEW
├── docs/PHASE3_PARTB_C.md           NEW  this guide
├── docs/README_PHASE3_PARTB_C_SECTION.md NEW  section to paste into README.md
└── results/phase3/                  README.md now; the rest is created by the scripts (real results only)
    ├── unsloth/  training_config.json, memory_estimate.json, cost_metrics.json, training_history.csv,
    │             training_loss.png, validation_loss.png, test_predictions.csv, test_generation_settings.json,
    │             run_log.txt, install_log.txt
    ├── comparison/  qlora_vs_unsloth.csv, qlora_vs_unsloth.md, scoreboard_row_unsloth.md
    └── deployment/  merge_verification.csv, merge_summary.json, gguf_metadata.json, conversion_log.txt,
                     chat_template_from_gguf.jinja, upload_record.json
```
Provisional runs write to `results/phase3/unsloth_smoke/` and `results/phase3/deployment_provisional/` instead.
`results/phase3/qlora/` and `results/phase3/lora/` belong to the Part A owner (same file names, see §7).
`README.md` and `SCOREBOARD.md` are shared: paste the section from `docs/README_PHASE3_PARTB_C_SECTION.md` into README.md; do not rewrite them.

---

## 4. How the code meets each requirement

**Part B (professor: same model, data, rank, learning rate, batch size and number of steps):**

- *Same model, really quantized the same way.* Unsloth normally swaps `Qwen/Qwen3-1.7B` for its own pre-quantized
  "dynamic" 4-bit repository, which leaves some layers unquantized. `use_exact_model_name: true` stops that. After loading,
  `inspect_4bit_model()` reads every `Linear4bit` layer: quant type, double quantization, block size 64, compute dtype,
  and counts that all 196 projections (28 × 7) are 4-bit and only `lm_head` is not. The run **stops** if anything differs
  from `phase3.quantization`.
- *Same data and template.* Same files (SHA-256 recorded), same split, examples built with the plain Hugging Face tokenizer
  and a copy of the Part A dataset class; Unsloth's tokenizer is compared but not used for the data.
- *Answer-only loss.* Checked on **every** example (decoded supervised text = answer + `<|im_end|>`) and on a padded batch.
- *Same training settings.* All `TrainingArguments` come from `phase3.training`; the run stops if the optimizer steps
  are not 114. `--smoke` writes to separate folders.
- *Unavoidable differences* (also written into `training_config.json`): Unsloth's kernels and gradient checkpointing; no
  `prepare_model_for_kbit_training` (Unsloth prepares the model itself and keeps the embeddings in fp16); a different random
  sequence for dropout masks and LoRA initialisation. Dropout stays 0.05 (in this Unsloth version dropout runs inside the
  fused kernel; older versions print a warning and fall back to a slower path; that would be reported, not "fixed").
- *Measurements.* See §7. Logical parameter counts via PEFT. Memory estimate saved before loading the model.
- *Answers.* Best checkpoint (re-evaluated to prove it), Qwen3 template, thinking off, greedy, 128 tokens: all 30 answers
  with empty `grader1`, `grader2`, `final_score`, `error_category`, `note` columns. No grades are invented.

**Part C Step 1:** fp16 base always (`dtype=torch.float16`, never `load_in_4bit`); before/after comparison on ids 1, 6, 16, 28
with identical prompts and decoding, plus next-token logit differences; standalone check (no `adapter_config.json`, no
`lora_` weights, reload without PEFT); 4-bit-base answers reported separately for a QLoRA adapter; adapter config checked
against the base model and `phase3.lora`.

**Part C Step 2:** llama.cpp route (two visible steps); options and Qwen3 support checked against the installed version;
commit hash recorded; F16 and Q4_K_M read back; sizes and reduction; tokenizer and chat template identical; SHA-256 of the
uploaded file; private repo only.

---

## 5. Running it in Colab

1. Unzip the files into your local copy of the repository, commit them to a branch (e.g. `phase3-partB-C`) and push.
2. **Part B:** open `notebooks/phase3_partB_unsloth.ipynb` in Colab (T4), set `BRANCH`, run sections 1–3; the runtime
   restarts; run 4–9 (smoke test). When the Part A owner confirms her settings, set `part_a_config_status: final` in
   `config.yaml`, push, re-run section 2 and then 10–14.
3. **Part C:** in a **new** runtime open `notebooks/phase3_partC_merge_gguf.ipynb`; sections 1–4; section 5 with the
   provisional adapter (`STATUS = "provisional"`), sections 6–7 to test everything. When the team has chosen the model,
   run 5–10 again with `STATUS = "final"`.

Command-line equivalents (from the repository folder):
```bash
python train_unsloth.py --smoke
python train_unsloth.py
python -m src.phase3_compare
python merge_and_convert.py merge --adapter cv-assistant-team11/team11-qlora --method qlora --status provisional
python merge_and_convert.py convert --status provisional --test_prompt
python merge_and_convert.py merge --adapter <chosen repo> --method <lora|qlora> --status final
python merge_and_convert.py convert --status final --test_prompt
python merge_and_convert.py upload --status final
```

---

## 6. What depends on whom

**I can do now:** install and test Unsloth; data and mask checks; smoke test; the provisional full Unsloth run; all
scripts; the merge + GGUF pipeline on a provisional adapter (if one is on the Hub or Drive) uploaded only to a test repo.

**After the Part A owner confirms her final settings:** update `config.yaml`, set `part_a_config_status: final`; final
Unsloth run, final measurements, final 30 answers.

**After the Part A owner's final results:** the comparison (needs her corrected `results/phase3/qlora/cost_metrics.json`
and graded answers); the choice of LoRA vs QLoRA (needs both graded); the final merge, GGUF and upload.

---

## 7. Measurement procedure (must be identical for corrected LoRA, QLoRA and Unsloth)

1. A **fresh runtime (or process) per run**. Check `torch.cuda.memory_allocated()` ≈ 0 before loading.
2. Window 1: `reset_gpu_peak()` → load model (+ `prepare_model_for_kbit_training` for QLoRA) + `get_peft_model` → `read_gpu_peak()`.
3. Window 2: `reset_gpu_peak()` → `trainer.train()` → `torch.cuda.synchronize()` → `read_gpu_peak()`; the time is the wall clock of `trainer.train()`.
4. Report `peak_allocated_training_gib` (the professor's `max_memory_allocated()` after training) and the whole-run peak.

Snippet for the Part A notebook (QLoRA shown; for LoRA drop the 4-bit lines and use `results/phase3/lora/`):

```python
import sys, time, torch
sys.path.insert(0, "/content/CV_Assistant")
from src import phase3 as p3h

mem_before = p3h.reset_gpu_peak()                       # must be ~0.0 in a fresh runtime
qlora_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb_config,
                                                   dtype=torch.float16, device_map="auto")
quant_check = p3h.inspect_4bit_model(qlora_model, {"bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
                                                   "bnb_4bit_compute_dtype": "float16"},
                                     LORA_CONFIG["target_modules"], qlora_model.config.num_hidden_layers)
qlora_model.config.use_cache = False
qlora_model = prepare_model_for_kbit_training(qlora_model, use_gradient_checkpointing=True)
qlora_model = get_peft_model(qlora_model, LoraConfig(**LORA_CONFIG))
load_window = p3h.read_gpu_peak()
params = p3h.count_parameters(qlora_model)
qlora_trainer = Trainer(...)                            # unchanged

p3h.reset_gpu_peak()
t0 = time.perf_counter(); result = qlora_trainer.train(); torch.cuda.synchronize()
secs = time.perf_counter() - t0
train_window = p3h.read_gpu_peak()
qlora_trainer.save_model(str(QLORA_DIR)); tokenizer.save_pretrained(str(QLORA_DIR))
st = qlora_trainer.state
rows = p3h.history_rows(st.log_history)
p3h.write_csv("results/phase3/qlora/training_history.csv", rows, list(rows[0].keys()))
p3h.write_json("results/phase3/qlora/cost_metrics.json", {
    "run": "qlora", "status": "final", "method": "QLoRA", "base_model": MODEL_NAME,
    "gpu_name": torch.cuda.get_device_name(0), **params,
    "measurement": {"mem_before_load_gib": mem_before,
                    "model_loaded_allocated_gib": load_window["allocated_now_gib"],
                    "peak_allocated_load_gib": load_window["peak_allocated_gib"],
                    "peak_allocated_training_gib": train_window["peak_allocated_gib"],
                    "peak_reserved_training_gib": train_window["peak_reserved_gib"],
                    "peak_allocated_whole_run_gib": max(load_window["peak_allocated_gib"],
                                                        train_window["peak_allocated_gib"])},
    "measurement_clean": mem_before < 0.05, "quantization_check": quant_check,
    "training_seconds": secs, "optimizer_steps": st.global_step,
    "best_validation_loss": st.best_metric, "best_checkpoint": st.best_model_checkpoint.split("/")[-1],
    "adapter_files_mb": p3h.adapter_files_size_mb(QLORA_DIR), "adapter_folder_mb": p3h.folder_size_mb(QLORA_DIR),
    "settings_fingerprint": p3h.settings_fingerprint_from_part_a(TRAINING_CONFIG, LORA_CONFIG, bnb_config,
                                                                 MODEL_NAME, MAX_LENGTH, SEED, False, 114),
})
# Test answers in the same format as Unsloth (empty grading columns):
qlora_model.eval()
preds = p3h.answer_tests(qlora_model, tokenizer, tests, {"do_sample": False, "num_beams": 1, "max_new_tokens": 128})
p3h.write_csv("results/phase3/qlora/test_predictions.csv", preds, p3h.PREDICTION_FIELDS)
```
(`tests = src.data.load_test_questions(src.config.load_config())` gives the 30 questions with `should_refuse`.)

---

## 8. Grading the Unsloth answers and the scoreboard (for the Part D teammate)

1. Copy `results/phase3/unsloth/test_predictions.csv` twice (grader 1, grader 2). Each grader fills only their own score
   (1 / 0.5 / 0, rules in `tests/README.md`), without looking at the other sheet.
2. Put both scores into the `grader1` / `grader2` columns of `test_predictions.csv`, settle disagreements, fill
   `final_score`, and for each answer below 1 an `error_category` (Phase 3 list: `format`, `missing_knowledge`,
   `refusal_error`, `forgetting`, `memorization`).
3. `python -m src.phase3_compare` then computes accuracy (Σ final / 30 × 100), refusal accuracy (ids 28–30 scored 1 / 3 ×
   100), grader agreement, and writes `results/phase3/comparison/scoreboard_row_unsloth.md`.
4. In `SCOREBOARD.md`, **keep the Phase 2 table exactly as it is**, add the Phase 3 table below it (professor's columns:
   Phase, Model, Method, Accuracy, Refusal accuracy, Peak GPU memory, Training time) and paste the Unsloth row there.
   Do **not** run `python score.py agree/summarize` for Phase 3 models: those commands rewrite the Phase 2 files
   `results/grader_agreement.json`, `results/summary.json` and `results/scoreboard_rows.md`.

---

## 9. Hugging Face (private organization `cv-assistant-team11`)

- Token: Colab Secret `HF_TOKEN` (or the `HF_TOKEN` environment variable). Fine-grained, write access to the org only.
  Never in code, notebooks, `config.yaml` or Git (`.env` is already ignored).
- Repository names are in `config.yaml → phase3.hub` (`team11-gguf`, `team11-lora`, `team11-qlora`, optional
  `team11-qlora-unsloth`); change them there if the team uses another convention.
- `upload` creates the repo with `private=True`, refuses a public repo and a provisional file, uploads the Q4_K_M GGUF, a
  model card and `gguf_metadata.json`, then reads back privacy, commit and file sizes into `upload_record.json`.
- Confirm by hand: logged in you see a **Private** badge and the file; in a private browser window the page gives 404.

---

## 10. Checklist: what you must run, check and submit

- [ ] Commit the new files; open both notebooks in Colab from that branch.
- [ ] Part B install works (or `INSTALL_PROBLEM.md` + `install_log.txt` committed).
- [ ] Smoke test: `matches_config: true`, 17,432,576 trainable parameters, loss decreasing.
- [ ] Settings confirmed with the Part A owner → `part_a_config_status: final`.
- [ ] Final run: `measurement_clean: true`, 114 steps, best loss re-evaluated, 30 answers, `hit_max_new_tokens` small.
- [ ] Commit `results/phase3/unsloth/` (not the smoke folder, not the adapter).
- [ ] When `results/phase3/qlora/cost_metrics.json` exists: `python -m src.phase3_compare`, commit `comparison/`.
- [ ] Report text for Part B: faster or not, less memory or not, by how much (from the table), quality change (after grading), and why.
- [ ] Part C provisional test passes; final adapter chosen by the team from graded results (write down who decided and why).
- [ ] Final merge verdict PASS; GGUF `all_checks_passed: true`; upload done; repo private; link works for the team.
- [ ] Commit `results/phase3/deployment/`. Report: conversion route, llama.cpp commit, F16 and Q4_K_M sizes.
- [ ] Your contribution line for the report.

## 11. Hand-over

| To | What |
|---|---|
| Part A owner | §1 problems 1–6; §7 snippet (so QLoRA and Unsloth are measured the same way) |
| Part D owner | `results/phase3/unsloth/test_predictions.csv` (+ `test_generation_settings.json`), `cost_metrics.json`, the two loss plots, `comparison/qlora_vs_unsloth.csv`, `scoreboard_row_unsloth.md`, `merge_verification.csv` (16-bit answers for the 16-bit vs GGUF comparison) |
| Deployment owner | Hub link `cv-assistant-team11/team11-gguf`, file name and size, `gguf_metadata.json`, `chat_template_from_gguf.jinja`, the thinking-off note (empty `<think>\n\n</think>\n\n` at the start of the assistant turn, stop on `<\|im_end\|>`, temperature 0), the 16-bit answers in `merge_verification.csv` for a side-by-side check |
| Report editor | the numbers above, the 4-bit check, the list of known Unsloth differences, the memory estimate vs measurement |

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ResolutionImpossible` / torch changed during install | a package wants another PyTorch | keep the constraints file; install exactly as in section 3; record in the install log |
| `Unsloth's 4-bit model does NOT match…` | pre-quantized Unsloth checkpoint or different bnb defaults | keep `use_exact_model_name: true`; read `problems` in `training_config.json` |
| `Optimizer steps: ran X …` | data count or batch settings changed | data must be 301/34; settings must equal Part A |
| `CUDA out of memory` | another process on the GPU | `!nvidia-smi`; new runtime |
| Answers never stop (`hit_max_new_tokens` high) | template / stop token | prompts must come from `apply_chat_template(..., enable_thinking=False)`; eos must be `<|im_end|>` |
| Merge verdict `CHECK` | wrong base, wrong adapter, template mismatch | compare `adapter_checks` in `merge_summary.json`; adapter must be from Qwen3-1.7B |
| `401` / `404` when loading the adapter | token missing or no access to the org | add `HF_TOKEN` secret with org access |
| `convert_hf_to_gguf.py` error about the tokenizer | very new/old llama.cpp vs transformers | pin `phase3.gguf.llama_cpp_ref` to the commit in a working `gguf_metadata.json` |
| Disk full during convert | merged + F16 + cache ≈ 12 GB | delete `/content/phase3_work/*/merged` only after the F16 GGUF exists |
