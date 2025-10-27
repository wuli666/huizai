from fastapi import FastAPI, File, UploadFile, Request, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import os
import json
import asyncio
import base64
from pathlib import Path
import shutil
from typing import Optional
import edge_tts
import uvicorn
import httpx
import sherpa_onnx
import tempfile
import soundfile as sf
import numpy as np
from asr_config import asr_config
import logging
from loguru import logger
import io
import wave

app = FastAPI()

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该设置具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 设置静态文件 - 直接从根目录服务，匹配Express.js的行为
app.mount("/static", StaticFiles(directory="."), name="static")

# 设置uploads目录的静态文件服务
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# 设置模板
templates = Jinja2Templates(directory=".")

# 创建uploads目录
uploads_dir = Path("uploads")
uploads_dir.mkdir(exist_ok=True)

# Sherpa-ONNX ASR配置
try:
    from asr_config import asr_config
    
    # 根据模型类型选择初始化方式
    if asr_config.use_sense_voice:
        # SenseVoice模型初始化
        asr_recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=asr_config.model_path,
            tokens=asr_config.tokens_path,
            num_threads=2,
            use_itn=True,  # 使用逆文本规范化
            debug=False,
            provider="cpu"
        )
        logger.info("✅ SenseVoice ASR模型初始化成功")
    else:
        # 其他模型类型的初始化（暂时留空，可以后续扩展）
        asr_recognizer = None
        logger.warning("暂不支持其他ASR模型类型")
        
except Exception as e:
    logger.error(f"❌ Sherpa-ONNX ASR初始化失败: {e}")
    asr_recognizer = None

# 添加中间件来处理静态文件的直接访问
@app.middleware("http")
async def serve_static_files(request: Request, call_next):
    """处理静态文件的直接访问，类似Express.js的express.static行为"""
    
    # 特别处理 /js/, /css/, /models/ 等路径以及各种文件类型
    if (request.url.path.startswith('/js/') or 
        request.url.path.startswith('/css/') or 
        request.url.path.startswith('/models/') or
        request.url.path.endswith(('.js', '.css', '.png', '.jpg', '.jpeg', '.gif', '.ico', '.svg', '.woff', '.woff2', '.ttf', '.eot', '.wav', '.mp3', '.ogg', '.m4a', '.aac'))):
        
        file_path = Path("." + request.url.path)
        if file_path.exists() and file_path.is_file():
            # 设置正确的MIME类型
            media_type = None
            headers = {}
            
            if file_path.suffix == '.wav':
                media_type = 'audio/wav'
                headers.update({
                    'Accept-Ranges': 'bytes',
                    'Cache-Control': 'no-cache',
                    'Access-Control-Allow-Origin': '*'
                })
            elif file_path.suffix == '.mp3':
                media_type = 'audio/mpeg'
                headers.update({
                    'Accept-Ranges': 'bytes',
                    'Cache-Control': 'no-cache',
                    'Access-Control-Allow-Origin': '*'
                })
            elif file_path.suffix == '.ogg':
                media_type = 'audio/ogg'
                headers['Access-Control-Allow-Origin'] = '*'
            elif file_path.suffix == '.m4a':
                media_type = 'audio/mp4'
                headers['Access-Control-Allow-Origin'] = '*'
            elif file_path.suffix == '.aac':
                media_type = 'audio/aac'
                headers['Access-Control-Allow-Origin'] = '*'
            else:
                headers['Access-Control-Allow-Origin'] = '*'
                
            return FileResponse(file_path, media_type=media_type, headers=headers)
    
    response = await call_next(request)
    return response

@app.get("/favicon.ico")
async def favicon():
    """处理favicon请求，避免404错误"""
    # 尝试查找favicon文件
    favicon_path = Path("./favicon.ico")
    if favicon_path.exists():
        return FileResponse(favicon_path, media_type="image/x-icon")
    
    # 如果没有favicon文件，返回204 No Content
    return Response(status_code=204)

@app.get("/")
async def root(request: Request):
    """首页"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_file(image: UploadFile = File(...)):
    """文件上传接口"""
    if not image:
        raise HTTPException(status_code=400, detail="未上传文件")
    
    # 获取文件扩展名
    file_ext = Path(image.filename).suffix
    filename = f"image{file_ext}"
    
    # 保存文件
    file_path = uploads_dir / filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)
    
    return {"message": "文件上传成功", "filename": filename}

@app.get("/edge_tts")
async def edge_tts_api(
    speaker: str = Query(default="zh-CN-XiaoxiaoNeural"),
    text: str = Query(default="你好哟,这里是测试")
):
    """Edge TTS接口"""
    try:
        print(f"🎤 Edge TTS请求: speaker='{speaker}', text长度={len(text)}")
        print(f"🎤 文本内容: '{text[:100]}{'...' if len(text) > 100 else ''}'")
        
        # 检查参数
        if not text.strip():
            raise HTTPException(status_code=400, detail="文本内容不能为空")
        
        if len(text) > 1000:  # 限制文本长度
            print("⚠️ 文本过长，截断到1000字符")
            text = text[:1000]
        
        print("🎤 开始生成TTS...")
        # 使用edge-tts生成音频
        communicate = edge_tts.Communicate(text, speaker)
        output_file = "output.wav"
        
        print(f"🎤 保存音频到: {output_file}")
        await communicate.save(output_file)
        
        print("🎤 读取音频文件并转换为base64...")
        # 读取音频文件并转换为base64
        with open(output_file, "rb") as audio_file:
            audio_data = audio_file.read()
            base64_audio = base64.b64encode(audio_data).decode('utf-8')
        
        print(f"✅ TTS生成成功: 音频大小={len(audio_data)}字节, base64长度={len(base64_audio)}")
        
        # 清理临时文件
        if os.path.exists(output_file):
            os.unlink(output_file)
            print(f"🗑️ 清理临时文件: {output_file}")
        
        return {"audio": base64_audio}
        
    except Exception as e:
        print(f"❌ Edge TTS异常: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"TTS生成失败: {str(e)}")

@app.get("/edit_config")
async def edit_config(model_path: str = Query(...)):
    """修改配置文件接口"""
    try:
        config_data = {"model_path": model_path}
        
        with open("config.json", "w", encoding="utf-8") as f:
            json.dump(config_data, f, ensure_ascii=False, indent=2)
        
        print(json.dumps(config_data, ensure_ascii=False))
        return {"message": "File updated successfully"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error writing file")

def get_subdirectories(dir_path: str):
    """获取目录下的所有子目录"""
    try:
        path = Path(dir_path)
        if not path.exists():
            return []
        
        directories = [item.name for item in path.iterdir() if item.is_dir()]
        return directories
    except Exception:
        return []

def read_config():
    """读取配置文件"""
    try:
        with open("config.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("model_path", "")
    except Exception:
        raise HTTPException(status_code=500, detail="Error reading file,配置文件不存在")

@app.get("/tts")
async def tts_page(request: Request):
    """文字转语音页面"""
    model_path = read_config()
    
    # 获取models目录下的所有目录
    target_dir = "./models/"
    directories = get_subdirectories(target_dir)
    model_list = json.dumps(directories, ensure_ascii=False)
    
    return templates.TemplateResponse(
        "live2d_test.html", 
        {
            "request": request, 
            "model_path": model_path, 
            "model_list": model_list
        }
    )

@app.get("/llm")
async def llm_page(request: Request):
    """大模型页面"""
    model_path = read_config()
    
    # 获取models目录下的所有目录
    target_dir = "./models/"
    directories = get_subdirectories(target_dir)
    model_list = json.dumps(directories, ensure_ascii=False)
    
    return templates.TemplateResponse(
        "live2d_llm.html", 
        {
            "request": request, 
            "model_path": model_path, 
            "model_list": model_list
        }
    )

@app.get("/tts_edge")
async def tts_edge_page(request: Request):
    """文字转语音 Edge页面"""
    model_path = read_config()
    
    # 获取models目录下的所有目录
    target_dir = "./models/"
    directories = get_subdirectories(target_dir)
    model_list = json.dumps(directories, ensure_ascii=False)
    
    return templates.TemplateResponse(
        "live2d_edge_tts.html", 
        {
            "request": request, 
            "model_path": model_path, 
            "model_list": model_list
        }
    )

@app.get("/llm_edge_tts")
async def llm_edge_tts_page(request: Request):
    """大模型 Edge TTS页面"""
    model_path = read_config()
    
    # 获取models目录下的所有目录
    target_dir = "./models/"
    directories = get_subdirectories(target_dir)
    model_list = json.dumps(directories, ensure_ascii=False)
    
    return templates.TemplateResponse(
        "live2d_llm_edge_tts.html", 
        {
            "request": request, 
            "model_path": model_path, 
            "model_list": model_list
        }
    )

@app.post("/api/chat")
async def ollama_proxy(request: Request):
    """Ollama代理接口，解决CORS跨域问题"""
    try:
        # 获取请求体
        body = await request.body()
        
        # 获取ollama服务地址，默认为localhost
        ollama_url = "http://localhost:11434/api/chat"
        
        # 创建流式响应生成器
        async def generate():
            try:
                async with httpx.AsyncClient(timeout=300.0) as client:
                    async with client.stream(
                        "POST",
                        ollama_url,
                        content=body,
                        headers={
                            "Content-Type": "application/json"
                        }
                    ) as response:
                        # 检查响应状态
                        if response.status_code != 200:
                            yield f"data: {{'error': 'Ollama服务响应错误: {response.status_code}'}}\n\n"
                            return
                        
                        # 逐块读取响应
                        async for chunk in response.aiter_text():
                            if chunk.strip():  # 只发送非空内容
                                yield chunk
                                
            except Exception as e:
                yield f"data: {{'error': 'Ollama连接错误: {str(e)}'}}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/plain",
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
                "Access-Control-Allow-Headers": "*",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive"
            }
        )
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama代理请求失败: {str(e)}")

@app.get("/api/ollama/status")
async def ollama_status():
    """检查Ollama服务状态"""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get("http://localhost:11434/api/tags")
            if response.status_code == 200:
                return {"status": "ok", "message": "Ollama服务运行正常"}
            else:
                return {"status": "error", "message": f"Ollama服务响应异常: {response.status_code}"}
    except Exception as e:
        return {"status": "error", "message": f"无法连接到Ollama服务: {str(e)}"}

@app.options("/api/chat")
async def ollama_options():
    """处理OPTIONS预检请求"""
    return JSONResponse(
        content={},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
            "Access-Control-Allow-Headers": "*"
        }
    )

@app.post("/api/asr")
async def speech_to_text(audio_file: UploadFile = File(...)):
    """语音识别接口 - 使用Sherpa-ONNX"""
    print("asr_recognizer:", asr_recognizer)
    if not asr_recognizer:
        raise HTTPException(status_code=500, detail="ASR服务未初始化")
    
    try:
        print("📁 开始处理音频文件...")
        print(f"📁 上传文件信息: 文件名={audio_file.filename}, 类型={audio_file.content_type}")
        
        # 保存上传的音频文件到临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix=".tmp") as temp_file:
            content = await audio_file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
            print(f"📁 临时文件保存至: {temp_file_path}")
        
        try:
            print("🎵 开始音频格式转换...")
            
            # 使用pydub处理各种音频格式
            try:
                from pydub import AudioSegment
                
                # 尝试加载音频文件（支持多种格式）
                if audio_file.content_type and "webm" in audio_file.content_type:
                    audio_segment = AudioSegment.from_file(temp_file_path, format="webm")
                elif audio_file.content_type and "ogg" in audio_file.content_type:
                    audio_segment = AudioSegment.from_file(temp_file_path, format="ogg")
                elif audio_file.content_type and "mp4" in audio_file.content_type:
                    audio_segment = AudioSegment.from_file(temp_file_path, format="mp4")
                else:
                    # 尝试自动检测格式
                    audio_segment = AudioSegment.from_file(temp_file_path)
                
                print(f"🎵 原始音频: 时长={len(audio_segment)}ms, 声道={audio_segment.channels}, 采样率={audio_segment.frame_rate}Hz")
                
                # 转换为单声道和16kHz采样率
                audio_segment = audio_segment.set_channels(1).set_frame_rate(asr_config.sample_rate)
                
                # 保存为WAV格式
                wav_file_path = temp_file_path + ".wav"
                audio_segment.export(wav_file_path, format="wav")
                print(f"🎵 转换后音频保存至: {wav_file_path}")
                
                # 使用soundfile读取转换后的WAV文件
                audio_data, sample_rate = sf.read(wav_file_path)
                print(f"🎵 音频信息: 采样率={sample_rate}Hz, 形状={audio_data.shape}")
                
                # 清理中间WAV文件
                os.unlink(wav_file_path)
                
            except ImportError:
                print("⚠️ pydub未安装，尝试直接使用soundfile...")
                # 回退到原始方法
                audio_data, sample_rate = sf.read(temp_file_path)
                print(f"🎵 音频信息: 采样率={sample_rate}Hz, 形状={audio_data.shape}")
            
            # 确保音频数据是float32格式
            audio_data = audio_data.astype(np.float32)
            
            # 如果采样率不匹配，进行重采样
            if sample_rate != asr_config.sample_rate:
                print(f"🎵 重采样: {sample_rate}Hz -> {asr_config.sample_rate}Hz")
                import resampy
                audio_data = resampy.resample(audio_data, sample_rate, asr_config.sample_rate)
            
            print(f"🎵 最终音频数据: 长度={len(audio_data)}, 类型={audio_data.dtype}")
            
            print("🤖 开始ASR识别...")
            # SenseVoice离线识别
            stream = asr_recognizer.create_stream()
            stream.accept_waveform(asr_config.sample_rate, audio_data)
            asr_recognizer.decode_streams([stream])
            recognized_text = stream.result.text.strip()
            print(f"🤖 ASR原始结果: '{recognized_text}'")
            
            if not recognized_text:
                return JSONResponse(
                    status_code=400,
                    content={"error": "语音识别失败，请确保音频包含清晰的语音"}
                )
            
            if recognized_text:
                print(f"✅ ASR识别结果: {recognized_text}")
                return {"text": recognized_text, "success": True}
            else:
                print("⚠️ 未识别到语音内容")
                return {"text": "", "success": True, "message": "未识别到语音内容"}
            
        finally:
            # 清理临时文件
            print(f"🗑️ 清理临时文件: {temp_file_path}")
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
            
    except Exception as e:
        print(f"❌ ASR处理异常: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"语音识别失败: {str(e)}")

if __name__ == "__main__":
    print("Application started and Listening on port 3000")
    print("请打开浏览器，访问 localhost:3000")
    uvicorn.run(app, host="localhost", port=3000) 