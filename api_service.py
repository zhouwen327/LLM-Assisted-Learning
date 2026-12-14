from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import json
import torch
import traceback
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer,pipeline
from elasticsearch import Elasticsearch
import asyncio
from datetime import datetime
import time
import edge_tts
import asyncio
from pathlib import Path
import os
import random

from knowledges import *

# ===== GPU/CPU 推理开关 =====
# 0 = CPU 推理, 1 = GPU 推理
IS_GPU = 1
# ============================



app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
tokenizer = None
es_client = None
gen_pipeline = None


AUDIO_DIR = "static/audio"
Path(AUDIO_DIR).mkdir(exist_ok=True)

# RAG配置
KB_INDEX = "tourism_qa"
RAG_SCORE_THRESHOLD = 10.0  
RAG_TOP_K = 3

SCORE_THRESHOLD = 5.0
OVERLAP_THRESHOLD = 0.1
SCORE_GAP = 0.1

kb = None

@app.on_event("startup")
async def load_model():
    global model, tokenizer, es_client, kb, device
    try:
        # 根据 IS_GPU 设置设备
        device = "cuda" if IS_GPU else "cpu"
        print(f"推理模式: {'GPU (CUDA)' if IS_GPU else 'CPU'}")
        print(f"使用设备: {device}")
        
        lora_checkpoint = "./qwen_lora_weights"
        print("正在加载模型...")

        model = AutoPeftModelForCausalLM.from_pretrained(
            lora_checkpoint,
            dtype=torch.float16 if IS_GPU else torch.float32,
            device_map="auto" if IS_GPU else "cpu"
        )
        model = model.merge_and_unload()
        
        # 确保模型在正确的设备上
        model = model.to(device)
        print("模型合并完成")

        tokenizer = AutoTokenizer.from_pretrained(lora_checkpoint)
        print("Tokenizer加载完成")
        
        gen_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=-1
        )


        kb = KnowledgeBase("data/tourism_qa.json")

        try:
            es_client = Elasticsearch(["http://localhost:9200"], request_timeout=10)
            if es_client.ping():
                print("Elasticsearch已连接")
            else:
                es_client = None
                print("Elasticsearch无响应，将使用纯模型模式")
        except Exception as e:
            es_client = None
            print(f"Elasticsearch不可用: {e}")

        print("模型和服务已启动")
        kb = KnowledgeBase("data/tourism_qa.json")
        print("知识库已就绪")

    except Exception as e:
        print(f"启动失败: {e}")
        traceback.print_exc()


def retrieve_from_kb(query: str):
    if not kb:
        return None, 0, 0.0
    hits = kb.search(query, top_k=RAG_TOP_K)
    
    if not hits:
        return None, 0, 0.0

    best_score, best_entry = hits[0]
    second_score,second_entry =hits[1] if len(hits) >1 else (0,None)

    
    answer = best_entry.get('answer',"")

    if not answer.endswith(("。", "！", "?", "？")):
        answer += "。"
    
    top1 = {

        "question": best_entry.get("question", ""),
        "answer": best_entry.get("answer", ""),
        "score": float(best_score),
    }

    top2 = None
    if second_entry is not None:
        top2 = {
            "question": second_entry.get("question", ""),
            "answer": second_entry.get("answer", ""),
            "score": float(second_score),
        }


    return answer, len(hits), top1, top2, best_score


def should_use_kb(query: str,
                   top1: dict | None,
                   top2: dict | None,
                   score_min: float = 5.0,
                   gap_min: float = 0.5,
                   overlap_ratio_min: float = 0.30):

    if not top1:
        return False, {"reason": "no_top1"}

    q_tokens = set(tokenize(query))
    t_tokens = set(tokenize(top1.get("question", ""))) | set(tokenize(top1.get("answer", "")))

    q_bigrams = {t for t in q_tokens if len(t) == 2}
    t_bigrams = {t for t in t_tokens if len(t) == 2}

    overlap = q_bigrams & t_bigrams
    overlap_ratio = len(overlap) / max(len(q_bigrams), 1)

    if overlap_ratio < overlap_ratio_min:
        return False, {
            "reason": "bigram_overlap_too_low",
            "overlap_ratio": round(overlap_ratio, 4),
            "overlap_ratio_min": overlap_ratio_min,
            "q_bigrams_size": len(q_bigrams),
            "overlap_bigrams_size": len(overlap)
        }

    top1_score = float(top1.get("score", 0.0))
    top2_score = float(top2.get("score", 0.0)) if top2 else 0.0
    gap = top1_score - top2_score

    if top1_score < score_min:
        return False, {"reason": "score_too_low", "top1_score": round(top1_score, 4)}

    top1_score = float(top1.get("score", 0.0))
    top2_score = float(top2.get("score", 0.0)) if top2 else 0.0
    gap = top1_score - top2_score

    if top1_score < score_min:
        return False, {"reason": "score_too_low", "top1_score": round(top1_score, 4)}

    effective_gap_min = gap_min
    if top1_score >= 10.0:
        effective_gap_min = min(effective_gap_min, 0.05)

    if gap < effective_gap_min:
        return False, {
            "reason": "gap_too_small",
            "gap": round(gap, 4),
            "gap_min": round(effective_gap_min, 4),
            "top1_score": round(top1_score, 4),
            "top2_score": round(top2_score, 4),
        }

    return True, {"reason": "kb_accepted", "overlap_ratio": round(overlap_ratio, 4)}

def cleanup_old_audio(audio_dir="./static/audio/", minutes_old=5):
    """删除超过指定分钟数的MP3文件"""
    now = time.time()
    cutoff = now - (minutes_old * 60)  # 转换为秒
    
    try:
        deleted_count = 0
        for filename in os.listdir(audio_dir):
            if filename.endswith('.mp3'):
                filepath = os.path.join(audio_dir, filename)
                if os.path.getctime(filepath) < cutoff:
                    os.remove(filepath)
                    deleted_count += 1
                    print(f"✓ 已删除: {filename}")
        if deleted_count > 0:
            print(f"本次清理共删除 {deleted_count} 个文件")
    except Exception as e:
        print(f"❌ 清理失败: {e}")
        

def generate_lip_sync_data(text: str, timestamp: int):
    """生成口型时间戳数据"""
    try:
        # 估计每个汉字的持续时间（毫秒）
        # 假设中文说话速度：每个字 ~150ms
        char_duration = 150
        total_duration = len(text) * char_duration
        
        lip_sync_data = []
        
        # 生成口型关键帧
        for i in range(0, int(total_duration), 50):  # 每50ms一帧
            time_ms = i
            # 用正弦波模拟口型变化
            progress = (i % 200) / 200.0  # 周期200ms
            mouth_value = (math.sin(progress * math.pi * 2) + 1) / 2  # 0-1之间
            
            # 添加随机波动使其更自然
            mouth_value += random.uniform(-0.05, 0.05)
            mouth_value = max(0, min(1, mouth_value))
            
            lip_sync_data.append({
                "time": time_ms,
                "value": float(mouth_value)
            })
        
        print(f"✓ 生成口型数据: {len(lip_sync_data)} 帧")
        return lip_sync_data
        
    except Exception as e:
        print(f"✗ 生成口型数据失败: {e}")
        return []


async def generate_speech(text: str, filename: str) -> tuple:
    """
    使用 edge-tts 生成语音
    返回 (文件路径, 时长_毫秒)
    """
    output_path = os.path.join(AUDIO_DIR, filename)
    
    try:
        # 使用 Microsoft Edge 的 TTS，中文使用 zh-CN
        communicate = edge_tts.Communicate(text, voice="zh-CN-XiaoxiaoNeural")
        await communicate.save(output_path)
        
        # 获取音频时长（简单估算：按字数和语速）
        # 一般中文语速：150-200 字/分钟，这里用 170
        duration_seconds = len(text) / 170 * 60
        duration_ms = int(duration_seconds * 1000)
        
        return output_path, duration_ms
    
    except Exception as e:
        print(f"TTS生成失败: {e}")
        raise

async def inference_sync(query: str, use_rag: bool = True):

    loop = asyncio.get_event_loop()
    
    def sync_inference():
        if use_rag:
            kb_answer, hit_count, top1, top2, max_score = retrieve_from_kb(query)
            use_kb, reason = should_use_kb(
                query,
                top1=top1,
                top2=top2,
                score_min=SCORE_THRESHOLD,
                gap_min=SCORE_GAP,
                overlap_ratio_min=OVERLAP_THRESHOLD
            )
            debug = {
                "hit_count": hit_count,
                "max_score": round(max_score, 2),
                "kb_decision": use_kb,
                "kb_reason": reason
            }

            if use_kb and kb_answer:
                answer = kb_answer
                source = "knowledge_base"
            else:
                answer = f"我目前没有可靠资料介绍{query}。如果你能确认具体地点/景点编号或提供更多上下文，我再帮你查证。"
                source = "not_found_in_kb"
        else:
            prompt = f"你是文旅大模型，简洁回答问题。问题：{query}\n回答："
            outputs = gen_pipeline(
                prompt,
                max_new_tokens=256,
                temperature=0.6,
                top_p=0.85,
                repetition_penalty=1.05,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
            answer = outputs[0]['generated_text'].replace(prompt, "").strip()
            source = "general_model"
            debug = {"hit_count": 0, "max_score": 0}
        
        return answer, source, debug
    
    # 推理放在 executor 里，避免阻塞
    answer, source, debug = await loop.run_in_executor(None, sync_inference)
    
    # ===== 第2部分：异步TTS（网络IO） =====
    timestamp = int(datetime.now().timestamp() * 1000)
    audio_filename = f"response_{timestamp}.mp3"
    
    try:
        output_path, duration_ms = await generate_speech(answer, audio_filename)
        audio_url = f"/static/audio/{audio_filename}"
        lip_sync_data = generate_lip_sync_data(answer, duration_ms)
        print(f"音频生成成功: {audio_url}")
    except Exception as e:
        print(f"音频生成失败: {e}")
        audio_url = None
        lip_sync_data = []
    
    return answer, source, audio_url, lip_sync_data, debug

async def run_inference(query: str, use_rag: bool = True):
    """直接异步调用，不需要executor"""
    return await inference_sync(query, use_rag)


@app.post("/query")
async def query_endpoint(request: dict):
    cleanup_old_audio(minutes_old=10)
    device_id = request.get("device_id", "unknown")
    query = request.get("query", "").strip()
    use_rag = request.get("use_rag", True)

    print(f"[{device_id}] 收到查询: {query}")

    if not query:
        return JSONResponse({"status": "error", "error": "查询为空"}, status_code=400)

    try:
        answer, source, audio_url, lip_sync_data, debug = await run_inference(query, use_rag)
        print(f"[{device_id}] 推理完成 (来源: {source}, 音频: {audio_url}, 命中: {debug['hit_count']})")

        return JSONResponse({
            "status": "success",
            "device_id": device_id,
            "query": query,
            "answer": answer,
            "source": source,
            "audio_url": audio_url,
            "lip_sync_data": lip_sync_data,
            "debug": debug,
            "timestamp": datetime.now().isoformat()
        })

    except Exception as e:
        print(f"[{device_id}] 错误: {e}")
        traceback.print_exc()
        return JSONResponse({
            "status": "error",
            "error": str(e),
            "device_id": device_id
        }, status_code=500)


@app.websocket("/ws/sync")
async def websocket_sync_endpoint(websocket: WebSocket):
    await websocket.accept()
    device_id = None

    try:
        while True:
            message = await websocket.receive_text()
            data = json.loads(message)

            msg_type = data.get("type")
            device_id = data.get("device_id")
            payload = data.get("payload", {})

            print(f"[{device_id}] {msg_type}: {payload}")

            if msg_type == "handshake":
                await websocket.send_json({
                    "type": "handshake_ack",
                    "status": "connected",
                    "server_timestamp": datetime.now().isoformat()
                })

            elif msg_type == "heartbeat":
                await websocket.send_json({
                    "type": "heartbeat_ack",
                    "sync_delay_ms": 50
                })

            elif msg_type == "screen_interaction":
                hotspot_id = payload.get("hotspot_id")
                query = f"介绍{hotspot_id}"
                answer, source, debug = await run_inference(query, use_rag=True)

                await websocket.send_json({
                    "type": "screen_response",
                    "hotspot_id": hotspot_id,
                    "answer": answer,
                    "source": source,
                    "target_devices": ["screen_001"]
                })

                await websocket.send_json({
                    "type": "vr_sync_command",
                    "action": "rotate_to_hotspot",
                    "hotspot_id": hotspot_id,
                    "target_devices": ["vr_001"]
                })

            elif msg_type == "vr_speech_query":
                query_text = payload.get("query_text")
                answer, source, debug = await run_inference(query_text, use_rag=True)

                await websocket.send_json({
                    "type": "vr_response",
                    "answer": answer,
                    "source": source,
                    "should_speak": True,
                    "target_devices": ["vr_001"]
                })

                await websocket.send_json({
                    "type": "screen_sync_display",
                    "content": answer,
                    "target_devices": ["screen_001"]
                })

    except Exception as e:
        print(f"WebSocket错误: {e}")
        traceback.print_exc()
    finally:
        print(f"[{device_id}] 连接已断开")


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def read_root():
    return FileResponse("static/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")