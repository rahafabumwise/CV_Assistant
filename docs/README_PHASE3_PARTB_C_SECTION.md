<!-- Paste this section into README.md under the Phase 3 heading. It covers Part B and Part C Steps 1-2 only. -->

### Phase 3, Part B: QLoRA with Unsloth

`train_unsloth.py` repeats the Part A QLoRA run with [Unsloth](https://github.com/unslothai/unsloth): same model
(`Qwen/Qwen3-1.7B`, loaded from the original repository and quantized to 4-bit NF4 with double quantization and fp16
compute, checked layer by layer), same 301/34 SFT split, native Qwen3 chat template with thinking off, loss on answers
only, and the same LoRA and training settings (r 16, alpha 32, dropout 0.05, 7 projections, lr 1e-4, warmup 5 %,
batch 1 × 8, 3 epochs = 114 steps, seed 42, best checkpoint by validation loss). All settings are in
`config.yaml → phase3:`.

```bash
# Colab, T4 GPU: notebooks/phase3_partB_unsloth.ipynb runs these steps with explanations
pip install -c constraints.txt transformers==4.57.1 peft==0.18.0 accelerate==1.11.0 ...   # see the notebook, section 3
pip install --no-deps unsloth==2026.12.5 unsloth_zoo==2026.12.4
python train_unsloth.py --smoke       # 60-step check, results/phase3/unsloth_smoke/ (not reported)
python train_unsloth.py               # results/phase3/unsloth/
python -m src.phase3_compare          # results/phase3/comparison/qlora_vs_unsloth.csv
```

Each run is a separate process, so GPU memory starts at zero. Peak memory = `torch.cuda.max_memory_allocated()` over
`trainer.train()` after `reset_peak_memory_stats()`; time = wall clock of `trainer.train()`. Results:
`results/phase3/unsloth/` (cost metrics, memory estimate written before training, loss history and curves, the 30 test
answers with grading columns). Differences from standard QLoRA that cannot be avoided are listed in
`training_config.json`. Unsloth adapter (optional): `cv-assistant-team11/team11-qlora-unsloth` (private).

### Phase 3, Part C Steps 1-2: merge and GGUF

`merge_and_convert.py` merges the better Part A adapter (chosen on the graded test answers) into the **fp16** base
model, checks that the merged model answers like the adapter, converts it with llama.cpp to an F16 GGUF and quantizes
it to Q4_K_M, checks the file (architecture, tokenizer, chat template), and uploads it to the private repository.

```bash
# Colab: notebooks/phase3_partC_merge_gguf.ipynb (Part A library versions; HF_TOKEN as a Colab secret)
python merge_and_convert.py merge --adapter cv-assistant-team11/team11-<lora|qlora> --method <lora|qlora> --status final
python merge_and_convert.py convert --status final --test_prompt
python merge_and_convert.py upload --status final
```

Results: `results/phase3/deployment/` (`merge_verification.csv`, `merge_summary.json`, `gguf_metadata.json` with the
llama.cpp commit and file sizes, `conversion_log.txt`, `upload_record.json`). Model:
[cv-assistant-team11/team11-gguf](https://huggingface.co/cv-assistant-team11/team11-gguf) (private).
Model weights and GGUF files are never committed. Full guide: [docs/PHASE3_PARTB_C.md](docs/PHASE3_PARTB_C.md).
