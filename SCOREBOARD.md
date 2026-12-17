# Scoreboard

Every row is scored on the same 30 test questions (`tests/test_questions.csv`; 3 should be refused: IDs 28–30). All models use greedy decoding and at most 128 new tokens.
Held-out perplexity is measured on the 2 held-out CPT documents (about 2,000 scored tokens; 512-token window, stride 256).

| Version | Held-out perplexity | Accuracy | Refusal accuracy | Avg. latency (s) | Notes |
|---|---|---|---|---|---|
| Small model, base | 21.05 | 0.0% | 0% (0/3) | 1.25 | GPT-2 small (124M) |
| + continued pretraining | 19.37 | 0.0% | 0% (0/3) | 1.25 | best epoch of 3, lr 5e-5, 18 documents (14,646 tokens) |
| + SFT | 39.54 | 23.3% | 33% (1/3) | 0.20 | 301 training pairs (+34 validation), lr 1e-4, answers-only loss |
| Larger model, zero-shot | not recorded | 25.0% | 0% (0/3) | not recorded | Phase 3 baseline (`results/phase3/baseline/`) |
| Larger model, 3-shot prompt | not recorded | 68.3% | 33% (1/3) | not recorded | Phase 3 baseline (`results/phase3/baseline/`) |
| Larger model + SFT — LoRA (16bit-base) | not recorded | 60.0% | 67% (2/3) | not recorded | Qwen3-1.7B, lr 2e-4, 3 epochs, peak alloc 3.64 GiB, 530.95s |
| Larger model + SFT — QLoRA (4bit-base) | not recorded | 65.0% | 100% (3/3) | not recorded | Qwen3-1.7B 4-bit NF4, lr 2e-4, 3 epochs, peak alloc 2.85 GiB, 704.79s |
| Larger model + SFT — QLoRA with Unsloth | not recorded | 60.0% | 100% (3/3) | not recorded | 4.39 GiB, 3.6 min (`results/phase3/comparsion/scoreboard_row_unsloth.md`) |
| Best model, Q4_K_M GGUF on a laptop — Local deployment | not recorded | 64.2% | 100% (3/3) | 4.00 | `team11-qwen3-1.7b-cv-assistant-Q4_K_M.gguf` (1.03 GiB), Ollama (`llama.cpp`, `num_gpu=0`, `repeat_penalty=1.0`), 12.87 tokens/s avg, 0 empty answers, inter-rater exact agreement 76.7% (23/30) |

Earlier runs on the first 11-document corpus (decision log only; a different held-out set, so the numbers are not comparable with the table above): held-out perplexity 19.84 → 18.91 and 19.84 → 18.97 (epoch 2 of 3 in both). See `results/cpt_runs_11_documents.json`.