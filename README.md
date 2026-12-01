# Gemma 4 Developer Agent — Graph-Only Code-Repair Agent via STaR Distillation + LoRA

My solo entry for the **Google Gemma 4 Developer Agent** competition (Kaggle, 2026): an autonomous
agent that **repairs software repositories** (SWE-bench-style) using **Gemma 4 31B**, taught to do so
by **self-distillation** of the base model and fine-tuned with a **LoRA adapter** on the quantized
(w4a16 QAT) weights.

The agent reads source code **only through a code graph + embeddings** (a deliberately hard
"graph-bounce" retrieval) rather than a `read_file` tool — so the model must learn to navigate a
repository the way the competition's retrieval environment exposes it.

> This repository is the **engineering pipeline** (data generation → curation → faithful rendering &
> loss-masking → training). The competition's task data, model weights/tokenizer, and the collected
> trajectories are **not** included (proprietary / large / host-provided — see *Data & weights*).

## Approach (STaR self-distillation → LoRA SFT)

1. **Type-2 collection** — rejection-sample the base 31B teacher N× per task with the graph-only
   8-tool agent; keep **only the trajectories that actually resolved the task** as SFT targets.
2. **Curation** — audit every trace for faithfulness / integrity / language; enforce **graph-only
   provenance** (exclude shell-read-source trajectories); strategy-aware **deduplication** and a
   per-task cap; a **31B LLM-judge** reviews reasoning quality/language (kept in-family for licensing).
3. **Render + loss mask** — render each trajectory into the **pinned Gemma chat template** and build
   a **sub-turn loss mask** that supervises *selected* reasoning + tool-calls and masks the prompt,
   tool declarations, observations and nudges. Verified by assertions and by **token-array parity
   against the live vLLM server's tokenization**.
4. **Export** — tokenized `input_ids` + `labels` (`-100` on masked positions), **fail-closed**, with a
   hashed freeze manifest.
5. **Train** — LoRA on the 31B QAT base. Two strategies: **bf16 pipeline** across 2×A100-80GB, and
   **QLoRA (nf4) + DDP** (one model copy per GPU, data-parallel).

## Engineering highlights

- **LoRA on a 31B quantized model across 2×80 GB.** The base is compressed-tensors **w4a16 (QAT)**;
  PEFT can't attach to packed weights, so the base is dequantized to bf16 (sharded) or re-quantized to
  nf4 (QLoRA) depending on the strategy.
- **Memory-efficient loss.** The 262,144-token vocabulary makes a full `[1, L, V]` logits tensor
  ~27 GB (fp32) for a 26k-token sequence — an instant OOM. The custom loss computes `lm_head` **only on
  the supervised positions** (`logits_to_keep` / direct decoder call), so full logits never
  materialize. Handles cross-shard device placement under pipeline parallelism.
- **Faithful, verified masking.** The mask combines speaker/tool provenance **and** per-span curation
  decisions (invalid tool-calls masked but kept in context; template-corruption quarantined; language
  review per span) — not "supervise everything in the turn". Assertions guarantee **zero loss on any
  observation token**, and the render is reconciled against the served tokenizer to ±1 token.
- **Serving-faithful rendering.** The render reconstructs the exact framework request (system prompt +
  identity + tool declarations) and is diffed token-for-token against the live vLLM `/tokenize`.

## Repository layout

```
agent/        agent config + the system prompt (graph-only, English-only policy) + eval config
collection/   reject_sample_local.py  — Type-2 rejection sampling (pod serves vLLM, local grades in Docker)
pipeline/     audit_traces_v2.py      — per-trace faithfulness / integrity / language audit
              selection_stageb.py     — source-reveal review + strategy-aware dedup + per-task cap
              b2_language_judge.py     — 31B LLM-judge reasoning/language review (no-hindsight protocol)
              render_mask.py          — Gemma chat-template render + sub-turn loss mask + assertions
              export_sft.py           — tokenized input_ids/labels export (fail-closed)
              freeze_manifest.py      — SHA256 freeze inventory
              clean_traces.py         — (early language cleaner; superseded by the B2 mask-based review)
training/     train_lora_sft.py       — bf16 LoRA (pipeline parallel), memory-efficient loss
              make_bf16_base.py       — one-time dequant of the w4a16 base for QLoRA
              train_lora_qlora_ddp.py — QLoRA (nf4) + DDP across GPUs
              QLORA_DDP_RUNBOOK.md    — run instructions
```

## Data & weights (not included)

Not committed, on purpose: the competition's **task snapshots, golden patches, code graphs/embeddings**
(host-provided), the **Gemma 4 weights and tokenizer**, and the **collected trajectories / exports**
(large, derived from host data). The scripts assume the original workspace layout; this repo documents
and implements the method, it is not a one-command reproduction.

## Stack

PyTorch · Hugging Face Transformers / PEFT · bitsandbytes · vLLM · LoRA / QLoRA ·
compressed-tensors (w4a16 QAT) · Docker · multi-GPU (pipeline & DDP) · tool-calling agents.

## License

MIT — see [LICENSE](LICENSE).
