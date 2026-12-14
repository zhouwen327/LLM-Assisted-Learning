# -*- coding: utf-8 -*-
"""
把 LoRA adapter 合并回基座，产出完整 HF 模型（供转 GGUF 用）。

用法：
  python merge_lora.py --base ~/QWen2.5-7B --adapter ./lora_out/final --out ./merged

注意：
  - 合并必须用 fp16/bf16 基座，量化过的 4-bit 权重无法合并
  - 内存峰值约为「基座 × 2」，7B 需要 30 GB 左右可用内存
  - 内存不够就别合并，直接用 convert_lora_to_gguf.py 转 adapter（省 15 GB 磁盘 + 30 GB 内存）
"""
import argparse, inspect, os, sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

V5 = int(transformers.__version__.split(".")[0]) >= 5


def mem_avail_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    a = ap.parse_args()

    for name, p in (("基座", a.base), ("adapter", a.adapter)):
        if not os.path.isdir(p):
            sys.exit(f"[fatal] {name} 目录不存在：{p}")
    if not os.path.exists(os.path.join(a.adapter, "adapter_config.json")):
        sys.exit(f"[fatal] {a.adapter} 里没有 adapter_config.json，不像是 LoRA 产物")

    avail = mem_avail_gb()
    print(f"[env] transformers {transformers.__version__} / 可用内存 {avail:.1f} GB")
    if 0 < avail < 26:
        print("[warn] 7B 合并通常需要 30 GB 左右可用内存，当前偏少，可能被 OOM killer 杀掉。")
        print("[warn] 更稳的做法：跳过合并，直接 convert_lora_to_gguf.py 转 adapter。")

    dt = torch.float16 if a.dtype == "fp16" else torch.bfloat16
    kw = {"dtype": dt} if V5 else {"torch_dtype": dt}

    print("[1/4] 加载基座（CPU）...")
    model = AutoModelForCausalLM.from_pretrained(
        a.base, device_map="cpu", low_cpu_mem_usage=True, **kw)

    print("[2/4] 挂载 adapter ...")
    model = PeftModel.from_pretrained(model, a.adapter)

    print("[3/4] 合并权重 ...")
    model = model.merge_and_unload()
    print(f"      合并后参数量 {sum(p.numel() for p in model.parameters())/1e9:.2f}B")

    print(f"[4/4] 保存到 {a.out} ...")
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)

    total = sum(os.path.getsize(os.path.join(a.out, f))
                for f in os.listdir(a.out) if f.endswith(".safetensors"))
    print(f"[done] {a.out} 共 {total/1024**3:.1f} GB")
    print("[next] python convert_hf_to_gguf.py %s --outtype q8_0 --outfile qwen25-tourism.gguf" % a.out)


if __name__ == "__main__":
    main()
#（注：内容由AI生成）