# -*- coding: utf-8 -*-
import argparse, json, os, sys, random

import torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          TrainingArguments, Trainer, set_seed)



def to_ids(t):
    """把各种返回形态统一成 list[int]：
       list/tuple | tokenizers.Encoding(.ids) | BatchEncoding(UserDict) | dict"""
    if isinstance(t, (list, tuple)):
        return [int(x) for x in t]
    ids = getattr(t, "ids", None)
    if ids is not None:
        return [int(x) for x in ids]
    try:
        if "input_ids" in t:
            return [int(x) for x in t["input_ids"]]
    except TypeError:
        pass
    raise TypeError(f"无法识别的 token 类型 {type(t)}，内容片段 {str(t)[:80]}")


def est_params(base: str) -> float:
    """按权重文件实际字节数估算参数量（bf16/fp16=2 字节，fp32=4 字节）"""
    import glob
    st = glob.glob(os.path.join(base, "*.safetensors"))
    if st:
        return sum(os.path.getsize(f) for f in st) / 2 / 1e9
    binf = glob.glob(os.path.join(base, "*.bin"))
    if binf:
        return sum(os.path.getsize(f) for f in binf) / 4 / 1e9
    return 0.0


class PadCollator:
    """右填充 + labels 补 -100，避免依赖 DataCollator 的版本差异"""
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        L = max(len(f["input_ids"]) for f in feats)
        input_ids = torch.full((len(feats), L), self.pad_id, dtype=torch.long)
        labels = torch.full((len(feats), L), -100, dtype=torch.long)
        attn = torch.zeros((len(feats), L), dtype=torch.long)
        for i, f in enumerate(feats):
            n = len(f["input_ids"])
            input_ids[i, :n] = torch.tensor(f["input_ids"])
            labels[i, :n] = torch.tensor(f["labels"])
            attn[i, :n] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="./QWen2.5-7B", help="HF 权重目录")
    p.add_argument("--data", default="./data/tourism_qa.json")
    p.add_argument("--out", default="./lora_out")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--bs", type=int, default=None, help="默认 7B=1、3B=4")
    p.add_argument("--accum", type=int, default=None, help="默认 7B=16、3B=4")
    p.add_argument("--lr", type=float, default=None, help="默认 7B=1e-4、3B=2e-4")
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--eval-ratio", type=float, default=0.08)
    p.add_argument("--smoke", type=int, default=0, help="只跑 N 步就退出")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-ckpt", action="store_true", default=True)
    return p.parse_args()


def load_data(path, tok, max_len, eval_ratio, seed):
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        for k in ("data", "data_list", "items", "samples"):
            if isinstance(raw.get(k), list):
                raw = raw[k]
                break
    if not isinstance(raw, list):
        sys.exit(f"[fatal] json 顶层不是数组也不是含 data 的对象，实际是 {type(raw)}")
    print(f"[data] {path}: {len(raw)} 条")
    if not raw:
        sys.exit("[fatal] 文件是空数组")

    ex, skipped = [], []
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            skipped.append((i, "不是对象")); continue
        q = str(r.get("instruction") or r.get("question") or "").strip()
        a = str(r.get("output") or r.get("answer") or "").strip()
        if not q or not a:
            skipped.append((i, "缺 instruction/output")); continue

        prompt_ids = to_ids(tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True))
        answer_ids = to_ids(tok(a, add_special_tokens=False)) + [tok.eos_token_id]
        ids = (prompt_ids + answer_ids)[:max_len]
        n = min(len(prompt_ids), len(ids))
        labels = [-100] * n + ids[n:]
        n_ans = sum(1 for t in labels if t != -100)
        if n_ans < 8:
            skipped.append((i, f"答案有效 token 只有 {n_ans}")); continue
        ex.append({"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)})

    print(f"[data] 可用 {len(ex)} 条，跳过 {len(skipped)} 条")
    if skipped:
        print(f"[data] 跳过样例：{skipped[:5]}")
    if not ex:
        print("[dump] 第一条原始数据：",
              json.dumps(raw[0], ensure_ascii=False)[:400])
        sys.exit("[fatal] 没有可用样本，看上面的 dump 判断字段名是否对得上")
    if 0 < len(ex) < 20:
        print("[warn] 可用样本不足 20 条，训练无意义，先补数据")

    lens = [len(e["input_ids"]) for e in ex]
    print(f"[data] 长度 min={min(lens)} 均={sum(lens)//len(lens)} max={max(lens)} token")

    # 肉眼确认 ChatML 与掩码
    first = ex[0]
    print("[check] 第一条解码：\n" +
          tok.decode(first["input_ids"])[:240].replace("\n", "⏎") + " ...")
    print(f"[check] 参与算 loss 的 token 数：{sum(1 for t in first['labels'] if t != -100)}")

    ds = Dataset.from_dict({k: [e[k] for e in ex] for k in ex[0]})
    if eval_ratio > 0 and len(ex) >= 30:
        sp = ds.train_test_split(test_size=eval_ratio, seed=seed)
        return sp["train"], sp["test"]
    return ds, None


def main():
    a = parse_args()
    set_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    print(f"[env] torch {torch.__version__} cuda {torch.version.cuda} "
          f"avail={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        sys.exit("[fatal] CUDA 不可用：确认在 WSL 里跑、nvidia-smi 正常")
    print(f"[env] GPU {torch.cuda.get_device_name(0)} "
          f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GiB")

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    train_ds, eval_ds = load_data(a.data, tok, a.max_len, a.eval_ratio, a.seed)

    # ---- 按模型规模自动选精度策略 ----
    n_param_b = est_params(a.base)
    big = os.environ.get("FORCE_4BIT") == "1" or n_param_b > 5
    print(f"[model] 估算参数量 {n_param_b:.2f}B -> " + ("4-bit QLoRA" if big else "fp16 LoRA"))
    bs = a.bs or (1 if big else 4)
    accum = a.accum or (16 if big else 4)
    lr = a.lr or (1e-4 if big else 2e-4)

    kw = dict(device_map={"": 0}, dtype=torch.bfloat16, use_kernels=False)
    if big:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        print("[model] 4-bit QLoRA 加载")
    else:
        print("[model] fp16/bf16 LoRA 加载")
    model = AutoModelForCausalLM.from_pretrained(a.base, **kw)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if big:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=a.grad_ckpt)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    model = get_peft_model(model, LoraConfig(
        r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    n_real = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"[model] 实际参数量 {n_real:.2f}B")
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        gradient_accumulation_steps=accum,
        num_train_epochs=a.epochs,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        optim="paged_adamw_8bit" if big else "adamw_torch",
        report_to="none",
        gradient_checkpointing=a.grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if a.grad_ckpt else None,
        eval_strategy="epoch" if eval_ds else "no",
        max_steps=a.smoke if a.smoke else -1,
        remove_unused_columns=False,
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=PadCollator(tok.pad_token_id))
    trainer.train()

    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f"[vram] 峰值 {peak:.1f} GiB / "
          f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GiB")

    if a.smoke:
        print("[smoke] 只跑了冒烟步数，不保存权重。去掉 --smoke 正式训练。")
        return
    out = os.path.join(a.out, "final")
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"[done] adapter 已保存到 {out}")


if __name__ == "__main__":
    main()
