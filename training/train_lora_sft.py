"""Train LoRA adapters on a frozen, dequantized Gemma base.

This path shards the bf16 model across devices in one process. Select hidden
states before applying the tied output projection on its owning device.
"""

import argparse
import math
import os
from pathlib import Path

if __package__:
    from .supervision import Collator, DEFAULT_DATA, load_dataset, shifted_targets
else:
    from supervision import Collator, DEFAULT_DATA, load_dataset, shifted_targets

TARGET_REGEX = r".*model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def make_sft_trainer(Trainer):
    import torch.nn.functional as F

    class SftTrainer(Trainer):
        """Project only the selected decoder states for one sequence at a time."""

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            ids = inputs["input_ids"]
            am = inputs.get("attention_mask")
            src, target = shifted_targets(ids, inputs["labels"])
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            decoder = getattr(base.model, "language_model", base.model)  # text decoder
            dec = decoder(input_ids=ids, attention_mask=am, use_cache=False)
            hidden = (
                dec.last_hidden_state if hasattr(dec, "last_hidden_state") else dec[0]
            )
            sel = hidden[0].index_select(0, src.to(hidden.device))  # [n_sup, H]
            lm_head = base.get_output_embeddings()
            logits = lm_head(sel.to(lm_head.weight.device)).float()  # [n_sup, vocab]
            tgt = target.to(logits.device)
            loss = F.cross_entropy(logits, tgt)
            return (loss, None) if return_outputs else loss

    return SftTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        required=True,
        help="base 31B QAT dir (e.g. /workspace/gemma_agent/model_31b)",
    )
    ap.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    ap.add_argument(
        "--out", required=True, help="adapter output dir (checkpoints per epoch)"
    )
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--grad-accum", type=int, default=8)  # micro-batch 1 -> effective 8
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "flash_attention_2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--max-len",
        type=int,
        default=0,
        help="drop traces longer than this (bf16 memory)",
    )
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch

    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_flash_sdp(True)
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    from transformers.utils.quantization_config import CompressedTensorsConfig
    from peft import LoraConfig, get_peft_model

    set_seed(a.seed)

    rows = load_dataset(a.data, a.max_len)
    if a.smoke:
        rows = sorted(rows, key=lambda r: -len(r["input_ids"]))[:2]
    print(
        f"dataset: {len(rows)} examples; supervised tokens = {sum(sum(1 for x in r['labels'][1:] if x != -100) for r in rows)}",
        flush=True,
    )

    # PEFT needs ordinary linear weights for this adapter path.
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        torch_dtype=torch.bfloat16,
        attn_implementation=a.attn,
        quantization_config=CompressedTensorsConfig(run_compressed=False),
        device_map="auto",
    )
    assert getattr(model.config, "tie_word_embeddings", False), (
        "expected tied embeddings on Gemma-4"
    )
    model.config.use_cache = False

    lora = LoraConfig(
        r=a.rank,
        lora_alpha=a.alpha,
        lora_dropout=a.dropout,
        target_modules=TARGET_REGEX,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()  # required for gradient checkpointing + PEFT
    # guard: no embedding/lm_head got adapters or became trainable (tying must stay intact)
    bad = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and ("embed" in n or "lm_head" in n)
    ]
    assert not bad, f"embeddings/head unexpectedly trainable: {bad[:3]}"
    model.print_trainable_parameters()

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            return rows[i]

    steps = max(1, (len(rows) // a.grad_accum)) * max(1, int(a.epochs))
    warmup_steps = 0 if a.smoke else max(1, round(steps * a.warmup_ratio))
    args = TrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        num_train_epochs=(1 if a.smoke else a.epochs),
        max_steps=(2 if a.smoke else -1),
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=a.weight_decay,
        max_grad_norm=a.max_grad_norm,
        optim="adamw_bnb_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        logging_nan_inf_filter=False,
        save_strategy=("no" if a.smoke else "epoch"),
        save_total_limit=4,
        report_to=[],
        remove_unused_columns=False,
        seed=a.seed,
        dataloader_num_workers=0,
    )
    trainer = make_sft_trainer(Trainer)(
        model=model, args=args, train_dataset=DS(), data_collator=Collator()
    )

    if a.smoke:
        out = trainer.train()
        if not math.isfinite(out.training_loss):
            raise FloatingPointError("Non-finite smoke-test training loss")
        if trainer.is_world_process_zero():
            print("SMOKE loss:", out.training_loss)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(a.out + "/smoke_adapter")  # adapter-only
        files = os.listdir(a.out + "/smoke_adapter")
        print(
            "saved adapter files:",
            files,
            "| adapter-only:",
            "adapter_model.safetensors" in files
            and not any("embed" in f for f in files),
        )
        return

    trainer.train()
    model.save_pretrained(a.out + "/final")
    print(
        "done; checkpoints per epoch in", a.out, "+ final adapter in", a.out + "/final"
    )


if __name__ == "__main__":
    main()
