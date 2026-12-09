| measure | unit | qlora_standard | qlora_unsloth | difference_unsloth_minus_qlora | saved_by_unsloth | saved_percent | speedup_x |
|---|---|---|---|---|---|---|---|
| Peak GPU memory, training window (max_memory_allocated) | GiB | pending | 4.3864 |  |  |  |  |
| Peak GPU memory, whole run (load + training) | GiB | pending | 4.3864 |  |  |  |  |
| Peak GPU memory reserved, training window | GiB | pending | 4.4199 |  |  |  |  |
| Model loaded (allocated after load + LoRA) | GiB | pending | 1.3222 |  |  |  |  |
| Training time (wall clock of trainer.train()) | s | pending | 215.8100 |  |  |  |  |
| Optimizer steps |  | pending | 114 |  |  |  |  |
| Best validation loss |  | pending | 0.8953 |  |  |  |  |
| Best checkpoint |  | pending | checkpoint-76 |  |  |  |  |
| Trainable parameters |  | pending | 17432576 |  |  |  |  |
| Total parameters (logical) |  | pending | 1738007552 |  |  |  |  |
| Trainable % | % | pending | 1.0030 |  |  |  |  |
| Adapter files size | MB | pending | 66.5510 |  |  |  |  |
| Accuracy (30 questions) | % | pending | pending |  |  |  |  |
| Refusal accuracy (ids 28-30) | % | pending | pending |  |  |  |  |

Sign convention: saved_by_unsloth > 0 means Unsloth used less memory / time; speedup_x < 1 means Unsloth was slower.

Checks:
- QLoRA (Part A) cost_metrics.json not available yet: every saving is pending. Do NOT use the old 5.834 GiB peak; it included ~3.4 GiB left over from the LoRA run.
- QLoRA answers: no predictions file; quality comparison pending.
- Unsloth answers: not graded (0/30 final scores); quality comparison pending.
