"""LoRA SFT trainer for the 31B QAT (w4a16) student on the frozen Stage-B pilot export.

Design (locked with user):
  base        : 31B QAT compressed-tensors, loaded run_compressed=True (Lever A) so it does
                NOT dequant to ~62 GB (memory 31b-sft-oom-root-cause-and-fix). Base FROZEN.
  LoRA        : rank 32, alpha 64, dropout 0.05, on the decoder linear projections only
                (proven target regex from the family-loss/parity work), NO embed/lm_head ->
                tied embeddings (tie_word_embeddings) preserved; we save ADAPTER-ONLY.
  data        : sft_export/*.json = {input_ids, labels} with labels already -100-masked by the
                Stage-B pipeline. We use THESE labels verbatim (no re-masking). No packing, no
                truncation (all <= 32768). micro-batch 1 + grad-accum 8 = effective batch 8.
  optim       : 8-bit AdamW, lr 2e-4 cosine, warmup 3%, wd 0.01, grad-norm 1.0, bf16,
                gradient checkpointing. 3 epochs, checkpoint adapter EACH epoch (pick best by
                held-out agentic eval afterwards).

Smoke (--smoke): 2 examples, 2 steps -> validates QAT load without OOM, LoRA attaches to the
target modules, loss flows through supervised tokens only, adapter saves with tying intact.

Run on the pod:  python train_lora_sft.py --model /workspace/gemma_agent/model_31b \
                     --data ./sft_export --out ./adapters/sft_pilot [--smoke]
"""
import argparse, json, os, glob, random
from pathlib import Path

TARGET_REGEX = r".*model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def load_dataset(data_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(data_dir) / '*.json'))):
        d = json.loads(Path(f).read_text())
        ids, labels = d['input_ids'], d['labels']
        assert len(ids) == len(labels), f'{f}: ids/labels length mismatch'
        assert any(x != -100 for x in labels), f'{f}: no supervised tokens'
        rows.append({'input_ids': ids, 'labels': labels, 'trace': d['trace']})
    return rows


def make_sft_trainer(Trainer):
    import torch
    import torch.nn.functional as F

    class SftTrainer(Trainer):
        """Compute logits ONLY at supervised source positions (via logits_to_keep), so we never
        materialize the full [1, seq, 262144] logits tensor (27 GB fp32 at seq=26k). Micro-batch 1."""
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop('labels')
            ids, am = inputs['input_ids'], inputs.get('attention_mask')
            assert ids.size(0) == 1, 'custom loss assumes per-device micro-batch 1'
            # Call the TEXT DECODER directly: this bypasses (a) the outer CausalLM forward's
            # full [1,L,262144] logits and (b) accelerate's output->fp32 conversion (which would
            # upcast every hidden state and OOM). We get one bf16 last_hidden_state (~280MB) and
            # run lm_head ourselves on ONLY the supervised positions.
            base = model.get_base_model() if hasattr(model, 'get_base_model') else model
            decoder = getattr(base.model, 'language_model', base.model)  # text decoder
            dec = decoder(input_ids=ids, attention_mask=am, use_cache=False)
            hidden = dec.last_hidden_state if hasattr(dec, 'last_hidden_state') else dec[0]
            target = labels[:, 1:]                        # label at t+1 is predicted from position t
            keep = target[0] != -100
            src = keep.nonzero(as_tuple=True)[0].to(hidden.device)
            sel = hidden[0].index_select(0, src)          # [n_sup, H]
            lm_head = base.get_output_embeddings()        # tied lm_head (weight likely on cuda:0)
            logits = lm_head(sel.to(lm_head.weight.device)).float()   # [n_sup, vocab]
            tgt = target[0][keep].to(logits.device)
            loss = F.cross_entropy(logits, tgt)
            return (loss, None) if return_outputs else loss

    return SftTrainer


class Collator:
    """Right-pad input_ids (pad_id), labels (-100), attention_mask (0). Uses OUR labels."""
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        m = max(len(b['input_ids']) for b in batch)
        ii, ll, am = [], [], []
        for b in batch:
            n = len(b['input_ids']); p = m - n
            ii.append(b['input_ids'] + [self.pad_id] * p)
            ll.append(b['labels'] + [-100] * p)
            am.append([1] * n + [0] * p)
        return {'input_ids': torch.tensor(ii), 'labels': torch.tensor(ll),
                'attention_mask': torch.tensor(am)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='base 31B QAT dir (e.g. /workspace/gemma_agent/model_31b)')
    ap.add_argument('--data', default=str(Path(__file__).resolve().parent / 'sft_export'))
    ap.add_argument('--out', required=True, help='adapter output dir (checkpoints per epoch)')
    ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--alpha', type=int, default=64)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--grad-accum', type=int, default=8)   # micro-batch 1 -> effective 8
    ap.add_argument('--warmup-ratio', type=float, default=0.03)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--max-grad-norm', type=float, default=1.0)
    ap.add_argument('--attn', default='sdpa', choices=['sdpa', 'flash_attention_2'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-len', type=int, default=0, help='drop traces longer than this (bf16 memory)')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('WANDB_DISABLED', 'true')
    # bf16 base (~63GB) + 26k-token activations is right at 80GB; reclaim fragmented reserved memory
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    import torch
    # Force Torch's memory-efficient SDPA (O(seq)); the math backend materializes a 26k x 26k x
    # heads attention matrix per layer (tens of GB) and OOMs. No flash_attn package needed.
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_flash_sdp(True)
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                              set_seed)
    from transformers.utils.quantization_config import CompressedTensorsConfig
    from peft import LoraConfig, get_peft_model
    set_seed(a.seed)

    rows = load_dataset(a.data)
    if a.max_len:  # drop the longest traces whose bf16 activations don't fit (pipeline per-GPU)
        kept = [r for r in rows if len(r['input_ids']) <= a.max_len]
        print(f'max_len {a.max_len}: kept {len(kept)}/{len(rows)} traces (dropped {len(rows)-len(kept)})', flush=True)
        rows = kept
    if a.smoke:  # the two LONGEST surviving traces -> worst-case memory test
        rows = sorted(rows, key=lambda r: -len(r['input_ids']))[:2]
    print(f'dataset: {len(rows)} examples; supervised tokens = {sum(sum(1 for x in r["labels"] if x!=-100) for r in rows)}', flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # LoRA training needs DECOMPRESSED weights: PEFT attaches to a plain bf16 .weight Linear.
    # run_compressed=True keeps w4a16 PACKED (no .weight) and PEFT's default dispatcher fails
    # ('Linear' has no attribute 'weight'). Decompressing dequants to bf16 (~62GB) -> needs an
    # 80GB GPU (proven: parity gate peaked ~61GiB). This is standard LoRA on a frozen bf16 base.
    # device_map='auto' shards the ~63GB bf16 base across both 80GB GPUs (naive pipeline),
    # leaving ~49GB/GPU for 26k-token activations. Single process (NOT torchrun/DDP).
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, attn_implementation=a.attn,
        quantization_config=CompressedTensorsConfig(run_compressed=False), device_map='auto')
    assert getattr(model.config, 'tie_word_embeddings', False), 'expected tied embeddings on Gemma-4'
    model.config.use_cache = False

    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                      target_modules=TARGET_REGEX, bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()  # required for gradient checkpointing + PEFT
    # guard: no embedding/lm_head got adapters or became trainable (tying must stay intact)
    bad = [n for n, p in model.named_parameters() if p.requires_grad and ('embed' in n or 'lm_head' in n)]
    assert not bad, f'embeddings/head unexpectedly trainable: {bad[:3]}'
    model.print_trainable_parameters()

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i): return rows[i]

    steps = max(1, (len(rows) // a.grad_accum)) * max(1, int(a.epochs))
    warmup_steps = 0 if a.smoke else max(1, round(steps * a.warmup_ratio))  # tf5.24 dropped warmup_ratio
    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, num_train_epochs=(1 if a.smoke else a.epochs),
        max_steps=(2 if a.smoke else -1),
        lr_scheduler_type='cosine', warmup_steps=warmup_steps, weight_decay=a.weight_decay,
        max_grad_norm=a.max_grad_norm, optim='adamw_bnb_8bit', bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=1, save_strategy=('no' if a.smoke else 'epoch'), save_total_limit=4,
        report_to=[], remove_unused_columns=False, seed=a.seed, dataloader_num_workers=0)
    trainer = make_sft_trainer(Trainer)(model=model, args=args, train_dataset=DS(),
                                         data_collator=Collator(pad_id))

    if a.smoke:
        out = trainer.train()
        print('SMOKE loss:', out.training_loss, '(finite:', (out.training_loss == out.training_loss), ')')
        Path(a.out).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(a.out + '/smoke_adapter')  # adapter-only
        files = os.listdir(a.out + '/smoke_adapter')
        print('saved adapter files:', files, '| adapter-only:', 'adapter_model.safetensors' in files and not any('embed' in f for f in files))
        return

    trainer.train()
    model.save_pretrained(a.out + '/final')
    print('done; checkpoints per epoch in', a.out, '+ final adapter in', a.out + '/final')


if __name__ == '__main__':
    main()
