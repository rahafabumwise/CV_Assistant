| measure | unit | qlora_standard | qlora_unsloth | difference_unsloth_minus_qlora | saved_by_unsloth | saved_percent | speedup_x |
|---|---|---|---|---|---|---|---|
| Peak GPU memory, training window (max_memory_allocated) | GiB | 2.8548 | 4.3864 | +1.5316 | -1.5316 | -53.65 |  |
| Peak GPU memory, whole run (load + training) | GiB | pending | 4.3864 |  |  |  |  |
| Peak GPU memory reserved, training window | GiB | 3.6152 | 4.4199 | +0.8047 | -0.8047 | -22.26 |  |
| Model loaded (allocated after load + LoRA) | GiB | pending | 1.3222 |  |  |  |  |
| Training time (wall clock of trainer.train()) | s | 704.7930 | 218.2800 | -486.5130 | +486.5130 | +69.03 | 3.229 |
| Optimizer steps |  | 57 | 57 | +0 |  |  |  |
| Best validation loss |  | 0.9037 | 0.9042 | +0.0005 |  |  |  |
| Best checkpoint |  | checkpoint-38 | checkpoint-38 |  |  |  |  |
| Trainable parameters |  | 17432576 | 17432576 | +0 |  |  |  |
| Total parameters (logical) |  | 1738007552 | 1738007552 | +0 |  |  |  |
| Trainable % | % | 1.0030 | 1.0030 | -0.0000 |  |  |  |
| Adapter files size | MB | 66.5510 | 66.5510 | +0.0000 |  |  |  |
| Accuracy (30 questions) | % | 65.0000 | 60.0000 | -5.0000 |  |  |  |
| Refusal accuracy (ids 28-30) | % | 100.0000 | 100.0000 | +0.0000 |  |  |  |

Sign convention: saved_by_unsloth > 0 means Unsloth used less memory / time; speedup_x < 1 means Unsloth was slower.

Checks:
- Settings identical.
