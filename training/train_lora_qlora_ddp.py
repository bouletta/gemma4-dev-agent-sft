"""QLoRA + DDP trainer: 4-bit (nf4) 31B base, ONE copy per GPU, data-parallel across both GPUs.

Why this is faster AND fits all 65 traces: the nf4 base is ~17 GB, so a whole model copy fits on
one 80 GB GPU (plenty of room for 26k-token activations) -- no pipeline sharding. With DDP the two
GPUs process DIFFERENT examples at once (~2x throughput) and there are no pipeline bubbles. Needs
the bf16 base made by make_bf16_base.py (bnb can't quantize compressed-tensors directly).

Single GPU per process means the logits_to_keep=<supervised positions> tensor stays on one device
(the cross-shard problem that forced the decoder-direct loss in the bf16 path does NOT occur here),
so the loss goes cleanly through model.forward -> DDP-safe gradient sync, and we still never build
the full [1,L,262144] logits.

Launch (both GPUs):
  torchrun --nproc_per_node=2 train_lora_qlora_ddp.py \
    --model model_31b_bf16 --out output_qlora --rank 16 --grad-accum 4 --epochs 3
"""
import argparse, json, os, glob
TARGET_REGEX = r".*model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def load_dataset(data_dir, max_len=0):
    rows = []
    for f in sorted(glob.glob(str(os.path.join(data_dir, '*.json')))):
        d = json.loads(open(f).read())
        assert len(d['input_ids']) == len(d['labels']), f
        if max_len and len(d['input_ids']) > max_len:
            continue
        rows.append({'input_ids': d['input_ids'], 'labels': d['labels']})
    return rows


class Collator:
    def __init__(self, pad_id): self.pad_id = pad_id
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


def make_trainer(Trainer):
    import torch, torch.nn.functional as F

    class QLoraTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop('labels')
            ids, am = inputs['input_ids'], inputs.get('attention_mask')
            assert ids.size(0) == 1, 'micro-batch must be 1'
            target = labels[:, 1:]
            keep = target[0] != -100
            src = keep.nonzero(as_tuple=True)[0]          # single GPU -> no cross-shard issue
            # through model.forward (DDP-safe); logits_to_keep computes lm_head ONLY on supervised
            # positions, so the full [1,L,262144] logits never materialize.
            out = model(input_ids=ids, attention_mask=am, logits_to_keep=src, use_cache=False)
            logits = out.logits[0].float()
            loss = F.cross_entropy(logits, target[0][keep].to(logits.device))
            return (loss, out) if return_outputs else loss

    return QLoraTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='the BF16 base dir from make_bf16_base.py')
    ap.add_argument('--data', default=str(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sft_export')))
    ap.add_argument('--out', required=True)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--grad-accum', type=int, default=4)   # x2 GPUs (DDP) -> effective batch 8
    ap.add_argument('--warmup-ratio', type=float, default=0.03)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--max-grad-norm', type=float, default=1.0)
    ap.add_argument('--attn', default='sdpa')
    ap.add_argument('--max-len', type=int, default=0)      # 0 = all 65 (nf4 fits 26k on one GPU)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('WANDB_DISABLED', 'true')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    local_rank = int(os.environ.get('LOCAL_RANK', 0))

    import torch
    torch.backends.cuda.enable_math_sdp(False)   # memory-efficient SDPA (math OOMs at 26k)
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainingArguments, set_seed)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    set_seed(a.seed)

    rows = load_dataset(a.data, a.max_len)
    if a.smoke:
        rows = sorted(rows, key=lambda r: -len(r['input_ids']))[:2]
    if local_rank == 0:
        print(f'dataset: {len(rows)} traces; supervised={sum(sum(1 for x in r["labels"] if x!=-100) for r in rows)}', flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, quantization_config=bnb, attn_implementation=a.attn,
        dtype=torch.bfloat16, device_map={'': local_rank})   # ONE full copy per GPU
    assert getattr(model.config, 'tie_word_embeddings', False), 'expected tied embeddings'
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=a.dropout,
                      target_modules=TARGET_REGEX, bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(model, lora)
    bad = [n for n, p in model.named_parameters() if p.requires_grad and ('embed' in n or 'lm_head' in n)]
    assert not bad, f'embeddings/head trainable: {bad[:3]}'
    if local_rank == 0:
        model.print_trainable_parameters()

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i): return rows[i]

    world = int(os.environ.get('WORLD_SIZE', 1))
    steps = max(1, len(rows) // (a.grad_accum * world)) * max(1, int(a.epochs))
    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, num_train_epochs=(1 if a.smoke else a.epochs),
        max_steps=(2 if a.smoke else -1), lr_scheduler_type='cosine',
        warmup_steps=(0 if a.smoke else max(1, round(steps * a.warmup_ratio))),
        weight_decay=a.weight_decay, max_grad_norm=a.max_grad_norm, optim='adamw_bnb_8bit',
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        ddp_find_unused_parameters=False, logging_steps=1,
        save_strategy=('no' if a.smoke else 'epoch'), save_total_limit=4,
        report_to=[], remove_unused_columns=False, seed=a.seed, dataloader_num_workers=0)
    trainer = make_trainer(Trainer)(model=model, args=args, train_dataset=DS(), data_collator=Collator(pad_id))

    if a.smoke:
        out = trainer.train()
        if local_rank == 0:
            print('SMOKE loss:', out.training_loss, '(finite:', out.training_loss == out.training_loss, ')')
        return
    trainer.train()
    if trainer.is_world_process_zero():
        trainer.save_model(a.out + '/final')
        print('done; per-epoch checkpoints in', a.out, '+ final adapter in', a.out + '/final')


if __name__ == '__main__':
    main()
