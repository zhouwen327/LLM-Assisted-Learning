import torch
import os
# 设置 HuggingFace 镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from torch import nn
from sentence_transformers import SentenceTransformer
from torch.nn import functional as F
import numpy as np
import json
import math
import re
from collections import Counter


def tokenize(text: str):
    """中文按 单字+二元组 切分，英文数字按词切分"""
    text = text.lower()
    tokens = re.findall(r'[a-z0-9]+', text)
    chars = re.findall(r'[\u4e00-\u9fff]', text)
    tokens += chars
    tokens += [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return tokens


class KnowledgeBase:

    def __init__(self, data_file: str, k1: float = 1.5, b: float = 0.75,model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        with open(data_file, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        # 顶层兼容：dict 取 values，list 直接用
        if isinstance(raw, dict):
            items = list(raw.values())
        else:
            items = raw

        self.entries = []
        skipped = 0
        for item in items:
            if not isinstance(item, dict):
                skipped += 1
                continue
            q = item.get('question') or item.get('instruction') or ''
            a = item.get('answer') or item.get('output') or ''
            q, a = q.strip(), a.strip()
            if q and a:
                self.entries.append({'question': q, 'answer': a})
            else:
                skipped += 1

        if self.entries:
            print(f"样例 -> 问: {self.entries[0]['question'][:30]} | 答: {self.entries[0]['answer'][:30]}")
        print(f"跳过 {skipped} 条（字段缺失或答案为空）")
        print(f"知识库加载完成，共 {len(self.entries)} 条")
        
        self.model = SentenceTransformer(model_name)

        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(e['question']) for e in self.entries]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.doc_freqs = [Counter(t) for t in self.doc_tokens]

        df = Counter()
        for tokens in self.doc_tokens:
            for t in set(tokens):
                df[t] += 1
        n = len(self.doc_tokens)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int = 3):
        """两阶段：先用 BM25 快速初筛，再用向量相似度精排"""
        if not self.entries:
            return []
        
        # 第一阶段：BM25 初筛（取前 20 条加速）
        q_tokens = tokenize(query)
        scores = []
        for i, tf in enumerate(self.doc_freqs):
            score = 0.0
            for t in q_tokens:
                if t not in tf:
                    continue
                f = tf[t]
                idf = self.idf.get(t, 0)
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avgdl)
                score += idf * f * (self.k1 + 1) / denom
            scores.append(score)
        
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:20]  # 初筛前20条
        
        # 第二阶段：用嵌入模型重排序（精准但慢）
        query_emb = self.model.encode(query, convert_to_tensor=True)
        reranked = []
        
        for idx, bm25_score in ranked:
            entry = self.entries[idx]
            combined_text = f"{entry['question']} {entry['answer']}"
            entry_emb = self.model.encode(combined_text, convert_to_tensor=True)
            
            # 混合分数：BM25 + 向量相似度
            
            similarity = float(F.cosine_similarity(query_emb.unsqueeze(0), entry_emb.unsqueeze(0)))
            hybrid_score = 0.3 * (bm25_score / 100) + 0.7 * similarity  # 权重可调
            reranked.append((hybrid_score, entry))
        
        reranked.sort(key=lambda x: x[0], reverse=True)
        return reranked[:top_k]