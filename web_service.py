from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import json
import torch
from torch import nn
import traceback
from ollama import AsyncClient
import asyncio
from datetime import datetime
import time
import edge_tts
from pathlib import Path
import os
import random
import math

from knowledges import *

# ===== 配置 =====
OLLAMA_BASE_URL = "http://localhost:11434"  # Ollama 服务地址
OLLAMA_MODEL = "qwen2.5:7b"  # 模型名称
# ============================

ENABLE_TTS = False

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局客户端
ollama_client = None
kb = None

AUDIO_DIR = "static/audio"
Path(AUDIO_DIR).mkdir(exist_ok=True)

# RAG配置
SCORE_THRESHOLD = 15.0
OVERLAP_THRESHOLD = 0.1
SCORE_GAP = 0.1


@app.on_event("startup")
async def load_model():
    global ollama_client, kb
    try:
    
        ollama_client = AsyncClient(host=OLLAMA_BASE_URL)
        
        # 测试连接
        response = await ollama_client.list()
        print(f" Ollama 已连接")
        print(f"可用模型: {[m['model'] for m in response['models']]}")
        
        # 检查目标模型是否存在
        available_models = [m['model'].split(':')[0] for m in response['models']]
        if "qwen2.5" not in available_models:
            print(f"⚠️ {OLLAMA_MODEL} 不存在，请先运行: ollama pull {OLLAMA_MODEL}")
        else:
            print(f"模型 {OLLAMA_MODEL} 已就绪")
        
        # 加载知识库
        kb = KnowledgeBase("data/tourism_qa.json")
        print("知识库已加载")

    except Exception as e:
        print(f"启动失败: {e}")
        traceback.print_exc()


def retrieve_from_kb(query: str):
    """从知识库检索答案"""
    if not kb:
        return None, 0, None, None, 0.0

    hits = kb.search(query, top_k=3)
    
    if not hits:
        return None, 0, None, None, 0.0

    best_score, best_entry = hits[0]
    second_score, second_entry = hits[1] if len(hits) > 1 else (0, None)

    answer = best_entry.get('answer', "")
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


def should_use_kb(query: str, top1: dict | None, top2: dict | None,
                   similarity_threshold: float = 0.55,
                   gap_threshold: float = 0.08):
    """
    基于混合相似度判断是否使用知识库答案
    
    Args:
        similarity_threshold: 混合分数阈值 (0~1)，推荐 0.5~0.6
        gap_threshold: top1 和 top2 分数的最小差值，推荐 0.05~0.1
    """
    if not top1:
        return False, {"reason": "no_top1"}
    
    top1_score = float(top1.get("score", 0.0))
    
    # 检查绝对分数
    if top1_score < similarity_threshold:
        return False, {
            "reason": "similarity_too_low",
            "top1_score": round(top1_score, 3),
            "threshold": similarity_threshold
        }
    
    # 检查与次优答案的差值
    top2_score = float(top2.get("score", 0.0)) if top2 else 0.0
    gap = top1_score - top2_score
    
    if gap < gap_threshold:
        return False, {
            "reason": "gap_too_small",
            "top1_score": round(top1_score, 3),
            "top2_score": round(top2_score, 3),
            "gap": round(gap, 3)
        }
    
    return True, {
        "reason": "kb_accepted",
        "score": round(top1_score, 3),
        "confidence": "high" if top1_score > 0.7 else "medium" if top1_score > 0.6 else "low"
    }


async def generate_speech(text: str, filename: str) -> tuple:
    """使用 edge-tts 生成语音"""
    output_path = os.path.join(AUDIO_DIR, filename)
    
    try:
        communicate = edge_tts.Communicate(text, voice="zh-CN-XiaoxiaoNeural")
        await communicate.save(output_path)
        
        # 估算时长
        duration_seconds = len(text) / 170 * 60
        duration_ms = int(duration_seconds * 1000)
        
        return output_path, duration_ms
    
    except Exception as e:
        print(f"TTS生成失败: {e}")
        return None, 0


def generate_lip_sync_data(text: str, duration_ms: int):
    """生成口型同步数据"""
    try:
        lip_sync_data = []
        
        for i in range(0, duration_ms, 50):
            progress = (i % 200) / 200.0
            mouth_value = (math.sin(progress * math.pi * 2) + 1) / 2
            mouth_value += random.uniform(-0.05, 0.05)
            mouth_value = max(0, min(1, mouth_value))
            
            lip_sync_data.append({
                "time": i,
                "value": float(mouth_value)
            })
        
        return lip_sync_data
        
    except Exception as e:
        print(f"生成口型数据失败: {e}")
        return []


async def inference_with_ollama(query: str, use_rag: bool = True):
    """
    使用 Ollama 进行推理（异步）
    """
    global ollama_client
    
    if use_rag:
        # 先尝试从知识库获取答案
        kb_answer, hit_count, top1, top2, max_score = retrieve_from_kb(query)
        use_kb, reason = should_use_kb(
                query, top1, top2,
                similarity_threshold=0.55,  
                gap_threshold=0.08
        )
        
        debug = {
            "hit_count": hit_count,
            "max_score": round(max_score, 2) if max_score else 0,
            "kb_decision": use_kb,
            "kb_reason": reason
        }

        if use_kb and kb_answer:
            answer = kb_answer
            source = "knowledge_base"
        else:
            # 知识库未命中，用模型生成
            prompt = f"你是文旅大模型，简洁回答问题。问题：{query}\n回答："
            
            try:
                # ✨ 异步调用 Ollama
                response = await ollama_client.generate(
                    model=OLLAMA_MODEL,
                    prompt=prompt,
                    stream=False,
                    options={
                        "temperature": 0.6,
                        "top_p": 0.85,
                        "num_predict": 256,
                    }
                )
                answer = response['response'].replace(prompt, "").strip()
                source = "ollama_model"
            except Exception as e:
                print(f"Ollama 推理失败: {e}")
                answer = f"抱歉，我暂时无法回答'{query}'。请稍后重试。"
                source = "error"
                debug["error"] = str(e)
    else:
        # 直接调用模型，不用知识库
        prompt = f"你是文旅大模型，简洁回答问题。问题：{query}\n回答："
        
        try:
            response = await ollama_client.generate(
                model=OLLAMA_MODEL,
                prompt=prompt,
                stream=False
            )
            answer = response['response'].replace(prompt, "").strip()
            source = "ollama_model"
            debug = {"kb_used": False}
        except Exception as e:
            print(f"Ollama 推理失败: {e}")
            answer = "模型服务暂时不可用"
            source = "error"
            debug = {"error": str(e)}

    return answer, source, debug


async def run_inference(query: str, use_rag: bool = True):
    """主推理流程"""
    answer, source, debug = await inference_with_ollama(query, use_rag)

    audio_url = None
    lip_sync_data = []
    
    
    if ENABLE_TTS:
        #  TTS 语音生成
        timestamp = int(datetime.now().timestamp() * 1000)
        audio_filename = f"response_{timestamp}.mp3"
        
        try:
            output_path, duration_ms = await generate_speech(answer, audio_filename)
            if output_path:
                audio_url = f"/static/audio/{audio_filename}"
                lip_sync_data = generate_lip_sync_data(answer, duration_ms)
                print(f"音频生成成功: {audio_url}")
            else:
                audio_url = None
                lip_sync_data = []
        except Exception as e:
            print(f"TTS 失败: {e}")
            audio_url = None
            lip_sync_data = []
    
    return answer, source, audio_url, lip_sync_data, debug


def cleanup_old_audio(audio_dir="./static/audio/", minutes_old=10):
    """删除过期音频文件"""
    now = time.time()
    cutoff = now - (minutes_old * 60)
    
    try:
        deleted_count = 0
        for filename in os.listdir(audio_dir):
            if filename.endswith('.mp3'):
                filepath = os.path.join(audio_dir, filename)
                if os.path.getctime(filepath) < cutoff:
                    os.remove(filepath)
                    deleted_count += 1
        if deleted_count > 0:
            print(f"✓ 清理 {deleted_count} 个过期音频文件")
    except Exception as e:
        print(f"清理失败: {e}")


# ============ REST API ============

@app.post("/query")
async def query_endpoint(request: dict):
    """REST API 查询端点"""
    if ENABLE_TTS:
        cleanup_old_audio(minutes_old=10)
    device_id = request.get("device_id", "unknown")
    query = request.get("query", "").strip()
    use_rag = request.get("use_rag", True)

    print(f"[{device_id}] 📝 查询: {query}")

    if not query:
        return JSONResponse({"status": "error", "error": "查询为空"}, status_code=400)

    try:
        answer, source, audio_url, lip_sync_data, debug = await run_inference(query, use_rag)
        print(f"[{device_id}]  完成 (来源: {source})")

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
        print(f"[{device_id}]  错误: {e}")
        traceback.print_exc()
        return JSONResponse({
            "status": "error",
            "error": str(e),
            "device_id": device_id
        }, status_code=500)


# ============ WebSocket ============

@app.websocket("/ws/sync")
async def websocket_sync_endpoint(websocket: WebSocket):
    """WebSocket 实时通信"""
    await websocket.accept()
    device_id = None

    try:
        while True:
            message = await websocket.receive_text()
            data = json.loads(message)

            msg_type = data.get("type")
            device_id = data.get("device_id")
            payload = data.get("payload", {})

            print(f"[{device_id}] 📡 {msg_type}")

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
                
                answer, source, audio_url, lip_sync_data, debug = await run_inference(query)

                await websocket.send_json({
                    "type": "screen_response",
                    "hotspot_id": hotspot_id,
                    "answer": answer,
                    "source": source,
                    "audio_url": audio_url,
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
                answer, source, audio_url, lip_sync_data, debug = await run_inference(query_text)

                await websocket.send_json({
                    "type": "vr_response",
                    "answer": answer,
                    "audio_url": audio_url,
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
        print(f"WebSocket 错误: {e}")
        traceback.print_exc()
    finally:
        print(f"[{device_id}] 🔌 连接已断开")


# ============ 静态文件 ============

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    return FileResponse("static/index.html")


if __name__ == "__main__":
    import uvicorn
    print("启动 FastAPI 服务...")
    print(f"Ollama 服务地址: {OLLAMA_BASE_URL}")
    print(f"使用模型: {OLLAMA_MODEL}")
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")