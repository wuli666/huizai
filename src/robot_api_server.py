from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException, File, UploadFile, Query
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import json
import logging
import threading
import queue
import os
from pathlib import Path
import base64
from typing import Dict, List, Optional
import shutil
import concurrent.futures
import uuid
from contextlib import asynccontextmanager

# 导入你的Robot类 (需要确保路径正确)
from .robot import Robot  # 使用相对导入

# 添加edge_tts导入
import edge_tts

app = FastAPI()

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 设置静态文件和模板
app.mount("/static", StaticFiles(directory="."), name="static")

# 设置uploads目录的静态文件服务
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

templates = Jinja2Templates(directory=".")

# 全局变量
robot_instance = None
connected_clients: Dict[str, WebSocket] = {}
audio_queue = asyncio.Queue()
message_queue = queue.Queue()  # 用于线程间消息传递

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class WebSocketManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.loop = None  # 存储主事件循环
    
    def set_event_loop(self, loop):
        """设置事件循环"""
        self.loop = loop
    
    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections.append(websocket)
        connected_clients[client_id] = websocket
        logger.info(f"Client {client_id} connected")
    
    def disconnect(self, websocket: WebSocket, client_id: str):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        if client_id in connected_clients:
            del connected_clients[client_id]
        logger.info(f"Client {client_id} disconnected")
    
    async def send_message(self, message: dict, client_id: Optional[str] = None):
        if client_id and client_id in connected_clients:
            try:
                await connected_clients[client_id].send_text(json.dumps(message))
            except Exception as e:
                logger.error(f"Error sending message to {client_id}: {e}")
        else:
            # 广播给所有连接的客户端
            for connection in self.active_connections:
                try:
                    await connection.send_text(json.dumps(message))
                except Exception as e:
                    logger.error(f"Error broadcasting message: {e}")
    
    def send_message_threadsafe(self, message: dict, client_id: Optional[str] = None):
        """线程安全的消息发送"""
        if self.loop and not self.loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(
                    self.send_message(message, client_id), 
                    self.loop
                )
            except Exception as e:
                logger.error(f"Error sending message threadsafe: {e}")
        else:
            # 如果没有事件循环，放入队列等待处理
            message_queue.put((message, client_id))

manager = WebSocketManager()

def dialogue_callback(message):
    """Robot对话回调函数，将消息发送给前端"""
    
    # 检查消息类型
    if isinstance(message, dict) and "type" in message:
        logger.info(f"🔧 收到特殊消息类型: {message['type']}")
        
        # 处理特殊类型的消息（工具调用相关）
        if message["type"] == "tool_calling":
            logger.info(f"🔧 发送工具调用开始消息: {message.get('tool_name')}")
            manager.send_message_threadsafe({
                "type": "tool_calling",
                "data": {
                    "tool_name": message.get("tool_name"),
                    "arguments": message.get("arguments", {})
                }
            })
            return
            
        elif message["type"] == "tool_result":
            logger.info(f"🛠️ 发送工具调用结果: {message.get('tool_name')} - 成功: {message.get('success')}")
            manager.send_message_threadsafe({
                "type": "tool_result", 
                "data": {
                    "tool_name": message.get("tool_name"),
                    "success": message.get("success", True),
                    "result": message.get("result", ""),
                    "error": message.get("error", "")
                }
            })
            return
            
        elif message["type"] == "async_tool_result":
            logger.info(f"📋 发送异步工具调用结果: {message.get('tool_name')} - 成功: {message.get('success')}")
            manager.send_message_threadsafe({
                "type": "async_tool_result", 
                "data": {
                    "tool_name": message.get("tool_name"),
                    "success": message.get("success", True),
                    "result": message.get("result", ""),
                    "error": message.get("error", "")
                }
            })
            return
            
        # ✅ 关键修复：添加TTS音频消息处理
        elif message["type"] == "tts_audio":
            logger.info(f"🔊 发送TTS音频消息，音频数据长度: {len(message.get('data', {}).get('audio', ''))}")
            manager.send_message_threadsafe({
                "type": "tts_audio",
                "data": message.get("data", {})
            })
            return
    
    # 处理普通对话消息
    if isinstance(message, dict) and "role" in message:
        logger.info(f"💬 发送对话消息: {message.get('role')}")
        # 发送对话消息
        manager.send_message_threadsafe({
            "type": "dialogue",
            "data": message
        })

async def generate_tts_audio(text: str, speaker: str = "zh-CN-XiaoxiaoNeural"):
    """生成TTS音频并返回base64"""
    try:
        logger.info(f"🎤 生成TTS音频: speaker='{speaker}', text长度={len(text)}")
        
        # 检查参数
        if not text.strip():
            return None
        
        if len(text) > 1000:
            logger.warning("⚠️ 文本过长，截断到1000字符")
            text = text[:1000]
        
        # 创建临时文件
        temp_dir = Path("tmp")
        temp_dir.mkdir(exist_ok=True)
        
        # 使用Edge TTS生成语音
        temp_filename = temp_dir / f"tts_{uuid.uuid4().hex}.wav"
        communicate = edge_tts.Communicate(text, speaker)
        await communicate.save(str(temp_filename))
        
        # 检查文件是否生成成功
        if not temp_filename.exists():
            logger.error("语音生成失败")
            return None
        
        # 读取生成的音频文件
        with open(temp_filename, 'rb') as f:
            audio_data = f.read()
        
        # 转换为Base64
        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
        
        # 清理临时文件
        try:
            temp_filename.unlink()
        except:
            pass
        
        logger.info(f"✅ TTS生成成功，音频大小: {len(audio_data)} bytes")
        return audio_base64
        
    except Exception as e:
        logger.error(f"❌ TTS生成失败: {e}")
        return None

def generate_and_send_tts(text: str):
    """在单独线程中生成TTS并发送给前端"""
    try:
        # 创建新的事件循环来运行异步函数
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        audio_base64 = loop.run_until_complete(generate_tts_audio(text))
        
        if audio_base64:
            # 发送音频给前端
            manager.send_message_threadsafe({
                "type": "tts_audio",
                "data": {
                    "audio": audio_base64,
                    "text": text
                }
            })
            logger.info("✅ TTS音频已发送给前端")
        else:
            logger.error("❌ TTS音频生成失败")
            
    except Exception as e:
        logger.error(f"❌ TTS生成和发送失败: {e}")
    finally:
        try:
            loop.close()
        except:
            pass

def handle_tool_call(tool_name: str, arguments: dict, client_id: str):
    """处理工具调用请求"""
    try:
        logger.info(f"🛠️ 执行工具调用: {tool_name}, 参数: {arguments}")
        
        if not robot_instance:
            manager.send_message_threadsafe({
                "type": "tool_result",
                "data": {
                    "tool_name": tool_name,
                    "success": False,
                    "error": "Robot实例未初始化"
                }
            }, client_id)
            return
        
        # 先发送工具调用开始的提示到对话框
        manager.send_message_threadsafe({
            "type": "tool_calling",
            "data": {
                "tool_name": tool_name,
                "arguments": arguments
            }
        }, client_id)
        
        # 使用Robot的TaskManager执行工具调用
        result = robot_instance.task_manager.tool_call(tool_name, arguments)
        
        if result.action.value[0] == 0:  # NOTFOUND
            manager.send_message_threadsafe({
                "type": "tool_result",
                "data": {
                    "tool_name": tool_name,
                    "success": False,
                    "error": f"未找到工具: {tool_name}"
                }
            }, client_id)
            
        elif result.action.value[0] == 1:  # NONE
            manager.send_message_threadsafe({
                "type": "tool_result",
                "data": {
                    "tool_name": tool_name,
                    "success": True,
                    "result": "工具执行完成（无返回结果）"
                }
            }, client_id)
            
        elif result.action.value[0] == 2:  # RESPONSE
            manager.send_message_threadsafe({
                "type": "tool_result",
                "data": {
                    "tool_name": tool_name,
                    "success": True,
                    "result": result.response,
                    "speak": True,
                    "speak_text": result.response
                }
            }, client_id)
            
        else:
            manager.send_message_threadsafe({
                "type": "tool_result", 
                "data": {
                    "tool_name": tool_name,
                    "success": True,
                    "result": f"工具执行成功，动作类型: {result.action}"
                }
            }, client_id)
            
    except Exception as e:
        logger.error(f"❌ 工具调用失败: {e}")
        manager.send_message_threadsafe({
            "type": "tool_result",
            "data": {
                "tool_name": tool_name,
                "success": False,
                "error": str(e)
            }
        }, client_id)

def vad_status_callback(status):
    """VAD状态回调函数，通知前端语音检测状态"""
    status_map = {
        'start': '🎤 检测到语音',
        'end': '⏹️ 语音结束', 
        'listening': '等待语音输入',
        'processing': '处理中...',
        'playing': '🔊 播放中，语音检测已暂停'  # 新增播放状态
    }
    
    display_status = status_map.get(status, str(status))
    manager.send_message_threadsafe({
        "type": "vad_status",
        "data": {
            "status": status,
            "display": display_status
        }
    })

def init_robot(config_path: str = "config/config.yaml"):
    """初始化Robot实例"""
    global robot_instance
    try:
        logger.info("🤖 正在初始化Robot...")
        
        robot_instance = Robot(config_path)
        robot_instance.listen_dialogue(dialogue_callback)
        
        # 添加VAD状态监听
        if hasattr(robot_instance, 'listen_vad_status'):
            robot_instance.listen_vad_status(vad_status_callback)
        
        # Robot现在正常在后端播放音频，不再发送给前端
        logger.info("✅ Robot将在后端播放音频")
        
        # 在单独的线程中启动Robot的核心组件，避免阻塞主线程
        def start_robot_services():
            try:
                if robot_instance is None:
                    logger.error("Robot实例为空，无法启动服务")
                    return
                    
                logger.info("🎤 启动语音识别和VAD...")
                if hasattr(robot_instance, 'start_recording_and_vad'):
                    robot_instance.start_recording_and_vad()
                else:
                    logger.warning("Robot实例缺少start_recording_and_vad方法")
                
                logger.info("🔄 启动语音处理循环...")
                # 语音处理循环
                while robot_instance and not robot_instance.stop_event.is_set():
                    try:
                        if robot_instance and hasattr(robot_instance, '_duplex'):
                            robot_instance._duplex()
                    except Exception as e:
                        logger.error(f"语音处理循环出错: {e}")
                        import time
                        time.sleep(0.1)  # 避免错误时快速循环
                        
            except Exception as e:
                logger.error(f"Robot服务启动失败: {e}")
                import traceback
                traceback.print_exc()
        
        # 在后台线程启动Robot服务，不阻塞主线程
        robot_thread = threading.Thread(target=start_robot_services, daemon=True)
        robot_thread.start()
        
        logger.info("✅ Robot初始化成功，服务正在后台启动...")
        return True
        
    except Exception as e:
        logger.error(f"❌ Robot初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return False

@app.on_event("startup")
async def startup_event():
    """应用启动时初始化Robot"""
    # 设置事件循环
    manager.set_event_loop(asyncio.get_event_loop())
    
    # 启动消息队列处理器
    async def process_message_queue():
        while True:
            try:
                if not message_queue.empty():
                    message, client_id = message_queue.get_nowait()
                    await manager.send_message(message, client_id)
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error(f"Error processing message queue: {e}")
                await asyncio.sleep(1)
    
    # 启动后台任务
    asyncio.create_task(process_message_queue())
    
    # 延迟初始化Robot，避免阻塞应用启动
    async def delayed_robot_init():
        await asyncio.sleep(2)  # 等待2秒让页面先加载
        logger.info("🚀 开始延迟初始化Robot...")
        
        def init_in_thread():
            success = init_robot()
            if not success:
                logger.warning("Robot initialization failed, some features may not work")
        
        # 在线程池中执行初始化，避免阻塞异步循环
        with concurrent.futures.ThreadPoolExecutor() as executor:
            executor.submit(init_in_thread)
    
    # 启动延迟初始化任务
    asyncio.create_task(delayed_robot_init())

@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭时清理资源"""
    global robot_instance
    if robot_instance:
        robot_instance.shutdown()

# 中间件处理静态文件
@app.middleware("http")
async def serve_static_files(request: Request, call_next):
    """处理静态文件的直接访问"""
    if (request.url.path.startswith('/js/') or 
        request.url.path.startswith('/css/') or 
        request.url.path.startswith('/models/') or
        request.url.path.endswith(('.js', '.css', '.png', '.jpg', '.jpeg', '.gif', '.ico', '.svg', '.woff', '.woff2', '.ttf', '.eot', '.wav', '.mp3', '.ogg', '.m4a', '.aac'))):
        
        file_path = Path("." + request.url.path)
        if file_path.exists() and file_path.is_file():
            media_type = None
            headers = {'Access-Control-Allow-Origin': '*'}
            
            if file_path.suffix in ['.wav', '.mp3', '.ogg', '.m4a', '.aac']:
                headers.update({
                    'Accept-Ranges': 'bytes',
                    'Cache-Control': 'no-cache',
                })
                
            return FileResponse(file_path, media_type=media_type, headers=headers)
    
    response = await call_next(request)
    return response

@app.get("/")
async def root(request: Request):
    """首页"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/robot_chat")
async def robot_chat_page(request: Request):
    """智能语音助手页面"""
    # 读取配置获取模型列表
    try:
        target_dir = "./models/"
        directories = []
        if os.path.exists(target_dir):
            directories = [item.name for item in Path(target_dir).iterdir() if item.is_dir()]
        
        model_list = json.dumps(directories, ensure_ascii=False)
        model_path = directories[0] if directories else ""
        
        return templates.TemplateResponse(
            "robot_live2d.html", 
            {
                "request": request, 
                "model_path": model_path, 
                "model_list": model_list
            }
        )
    except Exception as e:
        logger.error(f"Error loading robot chat page: {e}")
        raise HTTPException(status_code=500, detail="Failed to load page")

@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """WebSocket连接端点"""
    await manager.connect(websocket, client_id)
    
    try:
        while True:
            # 接收前端消息
            data = await websocket.receive_text()
            message = json.loads(data)
            
            # 处理不同类型的消息
            if message.get("type") == "user_input":
                # 用户文本输入，直接发送给Robot处理
                if robot_instance:
                    # 模拟用户语音输入到Robot
                    user_text = message.get("text", "")
                    if user_text.strip():
                        # 直接调用Robot的chat方法
                        threading.Thread(
                            target=robot_instance.chat,
                            args=(user_text,),
                            daemon=True
                        ).start()
                        
            elif message.get("type") == "tool_call":
                # 直接工具调用
                if robot_instance:
                    tool_name = message.get("tool_name", "")
                    arguments = message.get("arguments", {})
                    
                    # 在后台线程执行工具调用
                    threading.Thread(
                        target=handle_tool_call,
                        args=(tool_name, arguments, client_id),
                        daemon=True
                    ).start()
                    
            elif message.get("type") == "audio_finished":
                # 前端音频播放完成通知
                if robot_instance:
                    robot_instance.audio_playback_finished()
                    logger.info("🔊 收到前端音频播放完成通知")
                    
            elif message.get("type") == "status_request":
                # 状态查询
                await manager.send_message({
                    "type": "status",
                    "data": {
                        "robot_ready": robot_instance is not None,
                        "playing": robot_instance.player.get_playing_status() if robot_instance else False,
                        "vad_active": robot_instance.vad_start if robot_instance else False,
                        "chat_lock": robot_instance.chat_lock if robot_instance else False
                    }
                }, client_id)
                
            elif message.get("type") == "get_vad_status":
                # VAD状态查询
                if robot_instance:
                    await manager.send_message({
                        "type": "vad_status", 
                        "data": {
                            "status": "listening" if robot_instance.vad_start else "idle",
                            "display": "🎤 语音检测活跃" if robot_instance.vad_start else "⏸️ 语音检测暂停"
                        }
                    }, client_id)
                
    except WebSocketDisconnect:
        manager.disconnect(websocket, client_id)
    except Exception as e:
        logger.error(f"WebSocket error for client {client_id}: {e}")
        manager.disconnect(websocket, client_id)

@app.get("/api/robot/status")
async def robot_status():
    """获取Robot状态"""
    if robot_instance:
        return {
            "status": "ready",
            "playing": robot_instance.player.get_playing_status(),
            "chat_lock": robot_instance.chat_lock,
            "vad_active": robot_instance.vad_start,
            "recording": not robot_instance.stop_event.is_set()
        }
    else:
        return {"status": "not_ready", "playing": False, "chat_lock": False, "vad_active": False}

# 保留原有的兼容性接口
@app.get("/llm_edge_tts")
async def llm_edge_tts_page(request: Request):
    """重定向到新的Robot页面"""
    return await robot_chat_page(request)

@app.post("/upload")
async def upload_file(image: UploadFile = File(...)):
    """文件上传接口"""
    if not image:
        raise HTTPException(status_code=400, detail="未上传文件")
    
    # 获取文件扩展名
    file_ext = Path(image.filename).suffix if image.filename else ".jpg"
    filename = f"image{file_ext}"
    
    # 确保uploads目录存在
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # 保存文件
    file_path = uploads_dir / filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)
    
    return {"message": "文件上传成功", "filename": filename}

@app.get("/edge_tts")
async def edge_tts_api(
    text: str = Query(..., description="要转换的文本"),
    speaker: str = Query(default="zh-CN-XiaoxiaoNeural", description="语音角色")
):
    """Edge TTS语音合成接口"""
    try:
        logger.info(f"🎤 Edge TTS请求: speaker='{speaker}', text长度={len(text)}")
        
        # 检查参数
        if not text.strip():
            raise HTTPException(status_code=400, detail="文本内容不能为空")
        
        if len(text) > 1000:
            logger.warning("⚠️ 文本过长，截断到1000字符")
            text = text[:1000]
        
        # 创建临时文件
        temp_dir = Path("tmp")
        temp_dir.mkdir(exist_ok=True)
        
        # 使用Edge TTS生成语音
        logger.info("🎤 开始生成TTS...")
        
        try:
            # 直接生成音频文件
            temp_filename = temp_dir / f"tts_{uuid.uuid4().hex}.wav"
            communicate = edge_tts.Communicate(text, speaker)
            await communicate.save(str(temp_filename))
            
            # 检查文件是否生成成功
            if not temp_filename.exists():
                raise HTTPException(status_code=500, detail="语音生成失败")
            
            # 记录生成的音频信息
            with open(temp_filename, 'rb') as f:
                file_header = f.read(4)
                logger.info(f"🔍 生成的音频文件头: {file_header.hex()}")
                
                if file_header.startswith(b'RIFF'):
                    logger.info("✅ 生成WAV格式")
                elif file_header.startswith(b'\xff\xf3') or file_header.startswith(b'\xff\xfb'):
                    logger.info("📱 生成MP3格式")
                else:
                    logger.info(f"❓ 未知格式: {file_header.hex()}")
                    
        except Exception as e:
            logger.error(f"❌ Edge TTS生成失败: {e}")
            raise HTTPException(status_code=500, detail=f"语音生成失败: {str(e)}")
        
        # 读取生成的音频文件
        with open(temp_filename, 'rb') as f:
            audio_data = f.read()
        
        # 转换为Base64
        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
        
        # 清理临时文件
        try:
            temp_filename.unlink()
        except:
            pass
        
        logger.info(f"✅ TTS生成成功，音频大小: {len(audio_data)} bytes")
        
        return {"audio": audio_base64}
        
    except Exception as e:
        logger.error(f"❌ Edge TTS生成失败: {e}")
        raise HTTPException(status_code=500, detail=f"语音生成失败: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("🤖 智能语音助手服务器启动中...")
    print("请访问 http://localhost:3000/robot_chat")
    uvicorn.run(app, host="localhost", port=3000) 