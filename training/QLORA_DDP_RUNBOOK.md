# QLoRA with two GPU replicas

Run these commands from the repository root. This guide starts **after** curation and export. The training scripts expect the competition assets to be supplied locally.

## Prerequisites

- A local Gemma 4 31B W4A16 compressed-tensors base and tokenizer under `model_31b/`.
- A reviewed export in `pipeline/sft_export/`. Each JSON file contains `input_ids` and equal-length `labels`. Labels are the original token ID or `-100`. The [exporter](../pipeline/export_sft.py) also needs the template fixtures, audit and selection manifests, judge decisions and kept traces.
- A compatible CUDA environment with PyTorch, Transformers supporting the model and tensor-valued `logits_to_keep`, PEFT, Accelerate, bitsandbytes and compressed-tensors. The original workspace targeted two 80 GB GPUs. Dependency versions and hardware determine fit.
- Space for the original base, the converted BF16 shards (roughly 63 GB), checkpoints and temporary writes. Conversion also needs enough host RAM for the uncompressed model and working buffers.

Run `python training/check_selective_loss.py` first. This exercises CPU indexing and gradients only.

## Convert the base once

The conversion expands the packed weights before bitsandbytes loads them in NF4. Choose an unused output directory.

```bash
python training/make_bf16_base.py model_31b model_31b_bf16
```

## Check memory and loss on the longest examples

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --nproc_per_node=2 training/train_lora_qlora_ddp.py \
  --model model_31b_bf16 --data pipeline/sft_export --out output_smoke \
  --rank 16 --grad-accum 4 --smoke
```

Smoke mode selects up to the two longest eligible traces and runs two optimizer steps. Check the dataset count, trainable parameter count and finite training loss. Investigate memory failures before the full run. A `--max-len` filter **drops** longer examples, changing the training distribution.

## Train and evaluate

```bash
torchrun --nproc_per_node=2 training/train_lora_qlora_ddp.py \
  --model model_31b_bf16 --data pipeline/sft_export --out output_qlora \
  --rank 16 --grad-accum 4 --epochs 3
```

One sequence per GPU and four accumulation steps give eight sequences per full optimizer update. The original pilot configuration targeted 65 traces. The trainer reports the actual count from your export. It saves epoch checkpoints under `output_qlora/checkpoint-*` and the final adapter under `output_qlora/final`.

For comparison across runs, record the base revision, training dependencies, export manifest, filtered records and sampler seed. Evaluate on the intended W4A16 serving base with the adapter enabled and disabled. A successful smoke run leaves the held-out repair rate and the impact of switching quantization formats unresolved.
