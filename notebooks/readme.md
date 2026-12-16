Part B: QLoRA with Unsloth. We repeated the QLoRA run with Unsloth (v2026.12.5) on the same Tesla T4, with identical settings: the same model, data, 4‑bit NF4 setup, LoRA rank, learning rate, batch size and 57 steps. A script checked all of these automatically. Each run started in a fresh runtime, so memory measurements began at 0 GiB.

Unsloth trained 3.2× faster (218 s vs 705 s) but used more GPU memory (4.39 vs 2.85 GiB peak). Our estimate before training was 1.65 GiB: it predicted the loaded model well (1.26 vs 1.32 GiB measured), but missed about 2.7 GiB of temporary memory Unsloth uses during training.

Quality was the same: validation loss 0.9042 vs 0.9037, and accuracy 60% vs 65% with 3/3 refusals for both. 22 of the 30 answers were word‑for‑word identical to standard QLoRA. A 5‑point difference (1.5 questions) is within the noise of a 30‑question test. In our setup, Unsloth saves time, not memory.

Part C: merge and GGUF. We deployed the QLoRA adapter, which scored better than LoRA on the test questions (65% vs 60%; 3/3 vs 2/3 refusals). We merged it into the 16‑bit base model with merge_and_unload(). Before and after merging, the model gave identical answers on 4 test questions, including a refusal (maximum logit difference 0.031), and the merged model loaded on its own without the adapter.

Compared with the 4‑bit model QLoRA was trained on, the answers did change (0/4 identical). That comes from the change in precision, not from the merge, so the local model was graded separately.

With llama.cpp we converted the model to an F16 GGUF (3.21 GiB) and quantized it to Q4_K_M (1.03 GiB, 68% smaller). Checks on the file confirmed the architecture, vocabulary, stop token and the original Qwen3 chat template. It's uploaded privately as cv-assistant-team11/cv-assistant-gguf.
