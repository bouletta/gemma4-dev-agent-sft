# QLoRA + DDP run (all 65 traces, 2×80GB, faster)

Why: nf4 base ~17 GB fits ONE GPU with 26k activations, so no pipeline sharding and no OOM;
DDP runs a copy per GPU on different examples → ~2× throughput, no pipeline bubbles. Keeps all 65.

## Preconditions (free the GPUs/RAM from the bf16 run first)
- GPUs free (stop the bf16 `tmux` run).
- Disk: ~63 GB free in /workspace for the bf16 base.  `df -h /workspace`
- CPU RAM: ~63 GB free for the CPU dequant.             `free -g`
- deps already present: accelerate, peft, bitsandbytes (installed for the bf16 run).

## Step 1 — make the bf16 base (one-time, ~a few min, CPU)
```bash
cd /workspace/gemma_agent
python final_training/make_bf16_base.py model_31b model_31b_bf16
# -> model_31b_bf16/ (config.json + *.safetensors + tokenizer); ~63 GB on disk
```

## Step 2 — smoke (2 longest traces, both GPUs) — confirm fit + loss
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --nproc_per_node=2 final_training/train_lora_qlora_ddp.py \
  --model model_31b_bf16 --out output_qlora --rank 16 --grad-accum 4 --smoke 2>&1 | tail -25
```
Want: `trainable params …`, a finite `SMOKE loss`, no OOM on the 26k worst case.

## Step 3 — full run (ALL 65 traces, 3 epochs, per-epoch checkpoints)
```bash
tmux new -s qlora
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --nproc_per_node=2 final_training/train_lora_qlora_ddp.py \
  --model model_31b_bf16 --out output_qlora --rank 16 --grad-accum 4 --epochs 3 \
  2>&1 | tee qlora_full.log
```
- **Checkpoints every epoch** (`save_strategy=epoch`): `output_qlora/checkpoint-*` (adapter-only) for epochs 1/2/3 + `output_qlora/final`.
- All 65 traces: 65 × 3 = 195 passes ÷ 2 GPUs (DDP) ≈ ~98/GPU × ~280 s ≈ **~7–9 h** (comparable to
  the bf16 49-trace run; QLoRA's win is all-65-data + fitting 26k, NOT a big speedup — the no-flash
  mem-efficient SDPA is the shared bottleneck). Epoch-1 checkpoint ~2.5–3 h. Confirm with the smoke's s/it.
- Effective batch = 1 × grad_accum(4) × 2 GPUs = 8. For MORE updates/epoch (more adaptation), drop `--grad-accum` to 2 (effective 4) or 1.

## Notes / caveats
- Trains on an **nf4** base; you serve/eval on the **w4a16-QAT** base + this adapter. Minor quant
  mismatch (both are 4-bit of the same weights; QAT is 4-bit-robust) — fine for the pilot; flag for
  the final submission if results are close.
- If the smoke OOMs (shouldn't), add `--max-len 24000`.
- If DDP errors about unused params, set `ddp_find_unused_parameters=True` in the script.
- Launch with `torchrun` (NOT plain `python`) so both GPUs are used data-parallel.
