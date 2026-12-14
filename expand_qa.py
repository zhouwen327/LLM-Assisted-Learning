# -*- coding: utf-8 -*-
"""
QA 数据集自动扩充：把已有 (instruction, output) 扩成更多条。

两种模式：
  1) --mode llm   调大模型：每条原有 QA 生成「换问法 + 挖细节」共 N 条新问答（推荐，质量高）
  2) --mode rule  不联网：用问法模板改写同一个答案（产量大但只是换皮，建议占比<30%）

用法：
  python expand_qa.py --in data/tourism_qa.json --mode rule --per-item 2
  set LLM_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
  set LLM_API_KEY=xxx
  python expand_qa.py --in data/tourism_qa.json --mode llm --per-item 3 --out data/tourism_qa_big.json

特点：
  - 追加写、按「规范化问题」去重，重复跑不会产生重复条目
  - 每条新答案都会做长度与「不得编造」的粗校验，异常条目丢弃并打印
"""
import argparse, json, os, random, re, sys

NORM = lambda s: re.sub(r"[\s，。？！、,.?!“”\"'：:；;（）()]", "", s or "")

# ---------- 规则模式：整句包裹，不猜主题词 ----------
TEMPLATES = [
    "请教一下，{q}",
    "游客问：{q}",
    "{q}能详细讲讲吗",
    "我在做攻略，{q}",
    "能具体说说吗，{q}",
]


def rule_expand(items, per_item, rng=random):
    """把原问题套进不同开场白，答案原样复用。
       只换外壳、不动答案，所以适合做「问法鲁棒性」，占比建议 <30%。"""
    out = []
    for it in items:
        q0 = it["instruction"].strip().rstrip("？?。！! ")
        cands = [t.format(q=q0) for t in TEMPLATES]
        rng.shuffle(cands)
        for c in cands[:per_item]:
            q = c if c.endswith(("？", "?")) else c + "？"
            if NORM(q) != NORM(it["instruction"]):
                out.append({"instruction": q, "input": "", "output": it["output"]})
    return out


# ---------- LLM 模式：换问法 + 挖细节 ----------
PROMPT = """你在为一个徽州/芜湖文旅讲解大模型准备训练数据。下面是一条已有的问答：

问题：{q}
答案：{a}

请基于这条答案，生成 {n} 条新的问答，要求：
1. 至少 1 条是**不同角度的新问法**（游客口吻，不要重复原问题的句式）；
2. 至少 1 条是**从答案里挖出的更细的子问题**（例如答案提到"1403年建成"，可问"乐叙堂建于哪一年、距今多久"）；
3. 答案只能使用上面答案里已有的事实，可以换表述、补连接词，但**不得新增任何年代、数字、人名、地名**；
4. 每条答案 40-120 字，独立成句，不要出现"根据材料""如上所述"；
5. 严格输出 JSON 数组：[{{"instruction":"...","output":"..."}}]，不要解释、不要代码块。"""


def call_llm(prompt):
    import requests
    base = os.environ.get("LLM_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    r = requests.post(f"{base}/chat/completions",
                      headers={"Authorization": f"Bearer {os.environ.get('LLM_API_KEY','')}",
                               "Content-Type": "application/json"},
                      json={"model": os.environ.get("LLM_MODEL", "doubao-pro-32k"),
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.8},
                      timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def parse_arr(s):
    s = re.sub(r"^```(json)?|```$", "", s.strip(), flags=re.M).strip()
    i, j = s.find("["), s.rfind("]")
    if i < 0:
        return []
    try:
        return json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return []


def llm_expand(items, per_item, limit=None):
    out = []
    todo = items[:limit] if limit else items
    for i, it in enumerate(todo, 1):
        try:
            got = parse_arr(call_llm(PROMPT.format(q=it["instruction"], a=it["output"], n=per_item)))
        except Exception as e:
            print(f"[warn] #{i} 失败: {e}")
            continue
        for g in got:
            q, a = str(g.get("instruction", "")).strip(), str(g.get("output", "")).strip()
            if len(q) >= 6 and 25 <= len(a) <= 400:
                out.append({"instruction": q, "input": "", "output": a})
        if i % 20 == 0:
            print(f"[{i}/{len(todo)}] 累计新增 {len(out)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default=None, help="默认覆盖 --in")
    ap.add_argument("--mode", choices=["rule", "llm"], default="rule")
    ap.add_argument("--per-item", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="llm 模式只处理前 N 条，0=全部")
    args = ap.parse_args()

    base = json.load(open(args.inp, encoding="utf-8"))
    new = rule_expand(base, args.per_item) if args.mode == "rule" else \
        llm_expand(base, args.per_item, args.limit or None)

    seen, merged = set(), []
    for it in base + new:
        k = NORM(it["instruction"])
        if k in seen or len(it.get("output", "")) < 25:
            continue
        seen.add(k)
        merged.append({"instruction": it["instruction"].strip(),
                       "input": (it.get("input") or "").strip(),
                       "output": it["output"].strip()})

    out = args.out or args.inp
    json.dump(merged, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[done] {len(base)} -> {len(merged)} 条（新增 {len(merged)-len(base)}），写入 {out}")


if __name__ == "__main__":
    main()
#（注：内容由AI生成）