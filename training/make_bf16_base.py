"""ONE-TIME: dequantize the w4a16 QAT base to a bf16 checkpoint on disk.

bitsandbytes cannot 4-bit-quantize the compressed-tensors model directly (its config forces the
compressed-tensors quantizer), so QLoRA needs a plain bf16 copy to re-quantize to nf4.

Requires ~63 GB free DISK (/workspace) and ~63 GB CPU RAM (dequant runs on CPU so it doesn't
touch the GPUs). Run it when the GPUs are free of the bf16 run, or alongside if RAM allows.

Usage:  python make_bf16_base.py model_31b model_31b_bf16
"""
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.quantization_config import CompressedTensorsConfig

src = sys.argv[1] if len(sys.argv) > 1 else 'model_31b'
dst = sys.argv[2] if len(sys.argv) > 2 else 'model_31b_bf16'
print(f'dequantizing {src} -> {dst} (bf16, CPU) ...', flush=True)
m = AutoModelForCausalLM.from_pretrained(
    src, dtype=torch.bfloat16, device_map='cpu', low_cpu_mem_usage=True,
    quantization_config=CompressedTensorsConfig(dequantize=True))
assert getattr(m.config, 'tie_word_embeddings', False), 'expected tied embeddings'
m.save_pretrained(dst, safe_serialization=True, max_shard_size='5GB')
AutoTokenizer.from_pretrained(src).save_pretrained(dst)
print('done ->', dst, flush=True)
