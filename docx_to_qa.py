# -*- coding: utf-8 -*-
"""
导游录音转写 docx -> alpaca 格式 QA 数据集 (tourism_qa.json)

用法（WSL / Windows 均可）：
    # 1) 只清洗、切块，人工或模型再加工
    python docx_to_qa.py --docx 宏村讲解.docx --speaker 2 --out clean.txt

    # 2) 自动调大模型生成 QA（OpenAI 兼容接口，豆包/DeepSeek/本地 vLLM 都能用）
    export LLM_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"
    export LLM_API_KEY="你的key"
    export LLM_MODEL="doubao-pro-32k"          # 或本地 ollama 的 openai 兼容端点
    python docx_to_qa.py --docx 宏村讲解.docx --speaker 2 \
        --llm --out-json data/tourism_qa.json --per-chunk 6

依赖：python-docx, requests（pip install python-docx requests）
"""
import argparse, json, os, re, sys

TS = re.compile(r"(\d{2}:\d{2}:\d{2})\s*说话人(\d+)\s*[：:]\s*")


def read_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    parts = []
    for p in doc.paragraphs:
        t = p.text.strip()
        if t:
            parts.append(t)
    # 表格里也可能有文字
    for tb in doc.tables:
        for row in tb.rows:
            for c in row.cells:
                if c.text.strip():
                    parts.append(c.text.strip())
    return "\n".join(parts)


def split_by_speaker(raw: str):
    """把 '00:01:12  说话人2：内容' 切成 [(时间, 说话人号, 正文)]"""
    blocks = re.split(r"\n(?=\d{2}:\d{2}:\d{2}\s*说话人\d+\s*[：:])", raw)
    out = []
    for b in blocks:
        m = TS.search(b)
        if not m:
            continue
        body = b[m.end():].replace("\n", "").strip()
        if body:
            out.append((m.group(1), m.group(2), body))
    return out


def build_corpus(raw: str, keep: list) -> str:
    """只保留主讲人；keep 为空则全部保留"""
    blocks = split_by_speaker(raw)
    if not blocks:
        return raw
    keep = [str(k) for k in keep] if keep else [sp for _, sp, _ in blocks]
    return "\n".join(f"[{t}] {body}" for t, sp, body in blocks if sp in keep)


def chunk(text: str, size: int = 900, overlap: int = 100):
    """按句子边界切块，块首带上时间戳，便于模型定位"""
    sents = re.split(r"(?<=[。！？])", text)
    chunks, buf = [], ""
    for s in sents:
        if len(buf) + len(s) > size and buf:
            chunks.append(buf.strip())
            buf = buf[-overlap:] + s
        else:
            buf += s
    if buf.strip():
        chunks.append(buf.strip())
    return [c for c in chunks if len(c) > 80]


PROMPT = """你是文旅知识库的数据工程师。下面是一段导游实地讲解的语音转写（可能有识别错误、口语重复、个别字词同音错写）。

请从中提炼 {n} 组高质量问答对，用于微调旅游问答模型。要求：
1. 只使用材料中出现的事实，不得编造景点数据、年代、人名；材料里明显是语音识别错误的专有名词，按上下文纠正为通行写法。
2. 问题要像真实游客会问的（是什么/为什么/怎么来的/有什么讲究/在哪里/多少年），不要出现“根据材料”“文中”等字样。
3. 答案 60-150 字，信息密度高，保留具体数字、年代、典故、地名。
4. 覆盖不同侧面：历史沿革、空间布局、建筑构件、民俗典故、实用信息；不要 5 个问题都问同一栋房子。
5. 输出严格的 JSON 数组，元素形如 {{"instruction": "问题", "input": "", "output": "答案"}}，不要任何解释、不要 markdown 代码块。

材料：
{chunk}"""


def call_llm(prompt: str) -> str:
    import requests
    base = os.environ.get("LLM_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "doubao-pro-32k")
    r = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model,
              "messages": [{"role": "user", "content": prompt}],
              "temperature": 0.7},
        timeout=180,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def parse_json_array(s: str):
    s = re.sub(r"^```(json)?|```$", "", s.strip(), flags=re.M).strip()
    i, j = s.find("["), s.rfind("]")
    if i < 0 or j < 0:
        return []
    try:
        return json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return []


def norm(items):
    out, seen = [], set()
    for it in items:
        q = str(it.get("instruction", "")).strip()
        a = str(it.get("output", "")).strip()
        if len(q) < 6 or len(a) < 20:
            continue
        k = re.sub(r"[\s，。？！,.?!]", "", q)
        if k in seen:
            continue
        seen.add(k)
        out.append({"instruction": q, "input": str(it.get("input", "")).strip(), "output": a})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    ap.add_argument("--speaker", default="", help="保留的说话人号，逗号分隔，如 2 或 2,3；留空=全部")
    ap.add_argument("--out", default="clean.txt", help="清洗后文本落盘路径")
    ap.add_argument("--out-json", default="data/tourism_qa.json")
    ap.add_argument("--llm", action="store_true", help="调用大模型自动生成 QA")
    ap.add_argument("--per-chunk", type=int, default=6)
    ap.add_argument("--chunk-size", type=int, default=900)
    args = ap.parse_args()

    raw = read_docx(args.docx)
    keep = [s for s in args.speaker.split(",") if s.strip()]
    corpus = build_corpus(raw, keep)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w", encoding="utf-8").write(corpus)
    print(f"[ok] 清洗后 {len(corpus)} 字 -> {args.out}")

    if not args.llm:
        cs = chunk(corpus, args.chunk_size)
        print(f"[ok] 切成 {len(cs)} 块，可以直接喂给模型或人工出题")
        return

    chunks = chunk(corpus, args.chunk_size)
    all_qa = []
    if os.path.exists(args.out_json):                     # 增量：不覆盖已有数据
        all_qa = json.load(open(args.out_json, encoding="utf-8"))
        print(f"[ok] 已有 {len(all_qa)} 条，追加模式")
    for i, c in enumerate(chunks, 1):
        try:
            got = parse_json_array(call_llm(PROMPT.format(n=args.per_chunk, chunk=c)))
        except Exception as e:
            print(f"[warn] 第 {i} 块失败：{e}")
            continue
        all_qa = norm(all_qa + got)
        print(f"[{i}/{len(chunks)}] 本块 +{len(got)}，累计 {len(all_qa)}")
        json.dump(all_qa, open(args.out_json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    print(f"[done] {len(all_qa)} 条 -> {args.out_json}")


if __name__ == "__main__":
    main()
#（注：内容由AI生成）