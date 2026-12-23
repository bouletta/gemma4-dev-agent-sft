# Gemma 4 · Fine-tuning a code repair agent

I built a training pipeline for a Gemma 4 31B agent that navigates repositories through a code graph and semantic search. The central problem is deciding **which tokens a repair agent should learn to generate**. A useful trace contains tool outputs, unsuccessful calls and corrections alongside the steps that resolved the task.

This was my solo project for the Google Gemma 4 Developer Agent competition on Kaggle. The public repository includes the agent configuration, trace selection, loss masking and two adapter training paths. Competition tasks, trace exports and weights remain external. The public check below demonstrates training mechanics. There is no published repair-rate comparison.

[Agent policy](agent/prompts/system.md) · [Mask construction](pipeline/render_mask.py) · [CPU regression check](training/check_selective_loss.py) · [GPU runbook](training/QLORA_DDP_RUNBOOK.md)

## A concrete training example

Consider this simplified repair trace. The model needs to see the tool result to choose an edit, but predicting the result would train it to imitate the tool.

| Span | Kept in context | Direct loss | Reason |
|:--|:--:|:--:|:--|
| User describes a failing test | Yes | No | Input to the agent |
| Agent queries the code graph | Yes | Yes | Valid action |
| Tool returns a function definition | Yes | No | Observation from the environment |
| Agent submits a malformed edit | Yes | No | The next step needs the failure context |
| Agent corrects the edit | Yes | Yes | Valid recovery action |

The [renderer](pipeline/render_mask.py) aligns spans to tokens in the Gemma chat template. The [exporter](pipeline/export_sft.py) writes token IDs and labels, using `-100` for ignored positions. A label at index `t + 1` trains the prediction from hidden state `t`.

## Check the training loss on CPU

At 26,000 tokens and a vocabulary of 262,144, a full FP32 output tensor would occupy **27.3 GB** before gradients. If only 10% of next-token labels are supervised, projecting those positions alone would use about **2.7 GB** for that tensor. This is a shape calculation. Total memory also includes weights, activations and optimizer state.

Run the five checks from the repository root with Python and PyTorch. No model download, GPU, credentials or competition data are needed after installing PyTorch.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python training/check_selective_loss.py
```

The [check](training/check_selective_loss.py) calls both trainers' actual loss methods on a tiny causal model with tied embeddings. For the first valid target, final target, sparse labels and dense labels, it compares the scalar loss and every parameter gradient against full shifted cross-entropy. A hook counts the projected positions. In the sparse case, the output layer receives **3 of 8** hidden states.

This isolates the shift and indexing logic. Testing Gemma's own output transformations, quantization and distributed gradient synchronization requires the target model environment.

## From repair attempts to adapter weights

| Stage | Implementation | Engineering choice |
|:--|:--|:--|
| Collect | [Agent tools](agent/agent.yaml) and [rejection sampling](collection/reject_sample_local.py) | Sample multiple repairs from the base model and keep resolved trajectories after local Docker grading. |
| Curate | [Trace audit](pipeline/audit_traces_v2.py) and [selection](pipeline/selection_stageb.py) | Check retrieval provenance, exclude direct shell reads, deduplicate strategies and cap examples per task. |
| Supervise | [Language review](pipeline/b2_language_judge.py) and [rendering](pipeline/render_mask.py) | Mask rejected spans while preserving the history that led to a correction. |
| Freeze | [Export](pipeline/export_sft.py) and [manifest](pipeline/freeze_manifest.py) | Require review inputs for the training export and record the artifact hashes. |
| Fit | [Shared next-token selection](training/supervision.py) | Keep one trace per device and project only supervised positions. |

### Two training paths

- [BF16 LoRA](training/train_lora_sft.py) spreads the dequantized base across devices in one process. It selects decoder states before transferring them to the tied output head. Calling the head directly requires checking for any model-specific transformations in the full forward path.
- [NF4 QLoRA with DDP](training/train_lora_qlora_ddp.py) keeps a model replica on each GPU. It passes selected positions through `logits_to_keep` on the wrapped model. The extra quantization step can change behavior relative to the original W4A16 serving base.

## What would establish a repair improvement?

Hold out entire tasks before collecting trajectories. Give the base model and adapter the same repository snapshots, prompts, graph tools and time budget. Compare paired task resolutions, invalid calls, tool calls per attempt and elapsed time. Inspect regressions separately. Selecting successful traces can overrepresent easier tasks, so training loss alone cannot establish better repairs.

The [runbook](training/QLORA_DDP_RUNBOOK.md) lists the missing prerequisites and the commands for a populated workspace. The collection and curation scripts depend on the competition harness and local fixtures.

[MIT license for the code](LICENSE)
