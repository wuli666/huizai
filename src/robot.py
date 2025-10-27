import json
import queue
import threading
import uuid
from abc import ABC
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import argparse
import time
import re
import os
import base64

# 修复导入路径 - 使用相对导入
from src import (
    recorder,
    player,
    asr,
    llm,
    tts,
    vad,
    memory,
    rag
)
from .dialogue import Message, Dialogue
from .utils import is_interrupt, read_config, is_segment, extract_json_from_string
from .streaming_tts import StreamingTTSProcessor
from plugins.registry import Action
from plugins.task_manager import TaskManager

logger = logging.getLogger(__name__)

# 由于deepseek工具调用不太准，经常会输出到content，所以显示指明参数
sys_prompt = """
# 角色定义
你是辉仔，由辉途智能开发的牧场助手。你性格开朗、活泼，善于交流，并且具备基本的牧场知识，你的回复应该友好、口语化强一些。

#以下是历史对话摘要:
{memory}

# 回复要求
1. 你的回复应该简短，友好、口语化强一些。

2. 如果需要调用工具，先不要回答，调用工具后再回答，直接输出工具名和参数，输出格式```json\n{"function_name":"", "args":{}}```

3. 重要：当工具调用完成后，必须基于工具返回的结果来回答用户问题，不能忽略工具结果自己编造答案！

# 智能工具调用
你具备强大的工具调用能力，可以通过语音指令触发各种功能：

## 📚 文档查询工具
- search_local_documents： 当用户询问与本地文档相关的问题时使用
- 触发场景：查询、搜索、找、介绍、说明、解释、什么是、如何、怎么、为什么、API、接口、配置、使用方法、帮助、指导、教程、手册等
- 示例：用户问"什么是DHI"、"辉仔的特点"、"如何配置系统"等时，调用search_local_documents工具
- 重要：使用此工具后，必须基于查询到的文档内容回答，不能编造其他信息

## 🌤️ 其他工具
- get_weather: 当用户询问天气时使用
- get_day_of_week: 当用户询问时间、日期时使用  
- schedule_task: 当用户要设置提醒时使用
- web_search: 当用户询问网络相关的问题时使用
- aigc_manus: 复杂任务可调用此工具

# 重要：不要在回复中包含任何状态码、格式化标记或元信息
不要输出类似 [STATUS: READY]、LANG: [ZH],""**,这样的状态信息和符号，也不要输出自己的身份信息，除非用户主动去问，只输出自然的对话内容
"""

class Robot(ABC):
    def __init__(self, config_file):
        config = read_config(config_file)
        self.audio_queue = queue.Queue()

        self.recorder = recorder.create_instance(
            config["selected_module"]["Recorder"],
            config["Recorder"][config["selected_module"]["Recorder"]]
        )

        self.asr = asr.create_instance(
            config["selected_module"]["ASR"],
            config["ASR"][config["selected_module"]["ASR"]]
        )

        self.llm = llm.create_instance(
            config["selected_module"]["LLM"],
            config["LLM"][config["selected_module"]["LLM"]]
        )

        self.tts = tts.create_instance(
            config["selected_module"]["TTS"],
            config["TTS"][config["selected_module"]["TTS"]]
        )

        self.vad = vad.create_instance(
            config["selected_module"]["VAD"],
            config["VAD"][config["selected_module"]["VAD"]]
        )

        self.player = player.create_instance(
            config["selected_module"]["Player"],
            config["Player"][config["selected_module"]["Player"]]
        )

        self.memory = memory.Memory(config.get("Memory"))
        self.prompt = sys_prompt.replace("{memory}", self.memory.get_memory()).strip()

        self.vad_queue = queue.Queue()
        self.dialogue = Dialogue(config["Memory"]["dialogue_history_path"])
        self.dialogue.put(Message(role="system", content=self.prompt))#所以这里的逻辑是 通过大模型生成之前记忆的概述 然后放入prompt中再输入现有大模型

        # 初始化线程池
        self.executor = ThreadPoolExecutor(max_workers=6)

        self.vad_start = True

        # 打断相关配置
        self.INTERRUPT = config["interrupt"]
        self.silence_time_ms = int((1000 / 1000) * (16000 / 512))  # ms

        # 前端音频模式配置 - 强制启用前端音频模式
        self.frontend_audio_mode = True  # 强制启用前端音频模式
        logger.info("🔊 前端音频模式已启用，后端将不播放音频")

        # 线程锁
        self.chat_lock = False

        # 事件用于控制程序退出
        self.stop_event = threading.Event()

        self.callback = None
        self.vad_status_callback = None  # 新增VAD状态回调

        self.speech = []

       
        rag.Rag(config["Rag"]) 

        # 保留task_queue用于TaskManager兼容性，但现在主要使用新的后台RAG处理
        self.task_queue = queue.Queue()
        self.task_manager = TaskManager(config.get("TaskManager"), self.task_queue)
        self.start_task_mode = config.get("StartTaskMode")

        # 音频播放状态跟踪
        self.is_playing_audio = False
        self.audio_start_time = 0
        
        # 🚀 并行TTS管理系统（移除串行锁，改为并行处理）
        self.tts_futures = {}  # {序号: Future对象} - 按序号管理TTS任务
        self.tts_sequence = 0  # TTS序号计数器
        self.tts_sequence_lock = threading.Lock()  # 🔒 只保护序号生成
        self.next_play_sequence = 0  # 下一个应该播放的序号
        self.completed_tts = {}  # {序号: 音频数据} - 已完成的TTS
        self.tts_playback_lock = threading.Lock()  # 🔒 只保护播放顺序检查
        

        
        # 📊 时间统计系统
        self.timing_stats = {
            "llm_start_time": None,      # LLM开始时间
            "first_token_time": None,    # 首个token时间
            "first_tts_time": None,      # 首个TTS开始时间
            "first_audio_time": None,    # 首个音频播放时间
            "tts_segments": [],          # TTS片段时间统计
            "total_response_time": None, # 总响应时间
            "conversation_id": None      # 对话ID
        }
        
        # 🚫 异步任务状态管理（简化为布尔值）
        self.is_async_processing = False  # 是否正在处理异步任务（如RAG） - 简单布尔值，无需锁保护
        
        # 🔄 非阻塞RAG管理
        self.pending_rag_requests = queue.Queue()  # 待处理的RAG请求队列
        self.rag_context_map = {}  # RAG上下文映射 {request_id: context}
        self.rag_processing_lock = threading.Lock()  # 🔒 RAG上下文锁：保护rag_context_map字典的并发访问
        self.last_user_activity = time.time()  # 用户最后活动时间
        
        # 🎵 流式TTS处理器
        self.streaming_tts_processor = StreamingTTSProcessor(self)

    def listen_dialogue(self, callback):
        self.callback = callback

    def listen_vad_status(self, callback):
        """设置VAD状态监听回调"""
        self.vad_status_callback = callback
        # 初始状态通知
        if self.vad_status_callback:
            self.vad_status_callback("listening")

    def _notify_vad_status(self, status):
        """通知VAD状态变化"""
        if self.vad_status_callback:
            try:
                self.vad_status_callback(status)
            except Exception as e:
                logger.error(f"VAD状态通知失败: {e}")

    def _stream_vad(self):
        def vad_thread():
            while not self.stop_event.is_set():
                try:
                    data = self.audio_queue.get()
                    
                    # 🔄 关键修复：只有在VAD启用时才进行VAD检测
                    if self.vad_start:
                        vad_statue = self.vad.is_vad(data)
                        self.vad_queue.put({"voice": data, "vad_statue": vad_statue})
                    else:
                        # VAD暂停时，仍然把数据放入队列，但不进行VAD检测（vad_statue为None）
                        self.vad_queue.put({"voice": data, "vad_statue": None})
                except Exception as e:
                    logger.error(f"VAD 处理出错: {e}")
        consumer_audio = threading.Thread(target=vad_thread, daemon=True)
        consumer_audio.start()



    def _parallel_tts_processor(self):
        """🚀 并行TTS处理器 - 支持多个TTS并行生成，按序播放"""
        def tts_playback_monitor():
            """监控TTS完成情况，按序播放"""
            while not self.stop_event.is_set():
                try:
                    with self.tts_playback_lock:
                        # 检查下一个应该播放的TTS是否已完成
                        if (self.next_play_sequence in self.completed_tts and 
                            not self.is_playing_audio):
                            
                            # 获取并移除已完成的TTS
                            audio_data = self.completed_tts.pop(self.next_play_sequence)
                            sequence = self.next_play_sequence
                            self.next_play_sequence += 1
                            
                            logger.info(f"🔊 开始播放TTS序号[{sequence}]")
                            
                            # 📊 记录首个音频播放时间
                            if sequence == 0:  # 第一个音频片段
                                self._record_first_audio()
                            
                            # 设置播放状态
                            self.is_playing_audio = True
                            self.vad_start = False
                            self._notify_vad_status("playing")
                            
                            # 发送音频给前端
                            if self.callback:
                                self.callback({
                                    "type": "tts_audio",
                                    "data": audio_data
                                })
                    
                    time.sleep(0.01)  # 快速检查周期，减少播放延迟
                    
                except Exception as e:
                    logger.error(f"TTS播放监控出错: {e}")
                    time.sleep(0.1)
        
        tts_monitor = threading.Thread(target=tts_playback_monitor, daemon=True)
        tts_monitor.start()

    def _async_task_processor(self):
        """处理异步任务结果和后台RAG请求"""
        def task_processor_thread():
            logger.info("🔄 异步任务处理器线程已启动")
            
            while not self.stop_event.is_set():
                try:
                    # 🔄 使用阻塞的get方法，设置超时避免死锁
                    try:
                        rag_task = self.pending_rag_requests.get(timeout=1.0)
                        print(f"🚨 [DEBUG] 从队列取出RAG任务[{rag_task['request_id']}]")
                        logger.info(f"🔄 从队列取出后台RAG任务[{rag_task['request_id']}]，开始提交到线程池")
                        
                        # 在单独线程中处理RAG任务，避免阻塞
                        future = self.executor.submit(self._process_background_rag, rag_task)
                        logger.info(f"✅ RAG任务已提交到线程池[{rag_task['request_id']}]，Future: {future}")
                    except queue.Empty:
                        # 超时，继续循环
                        continue
                        
                except Exception as e:
                    logger.error(f"异步任务处理器出错: {e}")
                    import traceback
                    traceback.print_exc()
                    time.sleep(1)
            
            logger.info("🔄 异步任务处理器线程退出")
        
        task_processor = threading.Thread(target=task_processor_thread, daemon=True)
        task_processor.start()

    def _process_background_rag(self, rag_task):
        """处理后台RAG任务（真正的非阻塞）"""
        try:
            request_id = rag_task["request_id"]
            function_name = rag_task["function_name"]
            function_id = rag_task["function_id"]
            function_arguments = rag_task["function_arguments"]
            tool_result = rag_task["tool_result"]
            user_query = rag_task["user_query"]
            
            print(f"🚨 [DEBUG] 开始后台处理RAG[{request_id}]: {user_query}")
            logger.info(f"🚀 开始后台处理RAG[{request_id}]: {user_query}")
            logger.info(f"🔍 RAG工具结果长度: {len(tool_result) if tool_result else 0}")
            logger.info(f"🔍 RAG工具结果预览: {tool_result[:100] if tool_result else 'None'}...")
            
            # 创建一个独立的对话上下文来处理RAG结果
            temp_dialogue = self.dialogue.get_llm_dialogue().copy()
            
            # 添加工具调用和结果
            assistant_msg = {
                "role": "assistant",
                "tool_calls": [{"id": function_id, "function": {"arguments": json.dumps(function_arguments, ensure_ascii=False),
                                                               "name": function_name},
                               "type": 'function', "index": 0}]
            }
            temp_dialogue.append(assistant_msg)
            
            tool_msg = {
                "role": "tool",
                "tool_call_id": function_id,
                "content": tool_result
            }
            temp_dialogue.append(tool_msg)
            
            # 添加明确的指导，让LLM知道这是后台回复
            temp_dialogue.append({
                "role": "user",
                "content": f"请基于上面的工具查询结果回答我之前的问题：\"{user_query}\"。请说\"刚才你问的关于XX的问题，我已经找到答案了\"然后给出详细回答。"
            })
            
            # 调用LLM生成回复
            logger.info(f"🤖 调用LLM处理后台RAG，对话历史长度: {len(temp_dialogue)}")
            
            print(f"🚨 [DEBUG] 开始调用LLM")
            llm_responses = self.llm.response(temp_dialogue)
            print(f"🚨 [DEBUG] LLM响应获取成功")
            
            response_message = []
            accumulated_content = ""
            sentence_buffer = ""  # 🎵 后台RAG也支持流式TTS
            message_id = str(uuid.uuid4())
            tts_generated_count = 0  # 🎵 TTS片段计数
            chunk_count = 0  # 调试计数器
            
            for chunk in llm_responses:
                chunk_count += 1
                content = chunk
                if content is not None and len(content) > 0:
                    response_message.append(content)
                    accumulated_content += content
                    logger.debug(f"🔍 后台RAG LLM chunk[{chunk_count}]: {content[:50]}...")
                    
                    # 🎵 后台RAG进行流式TTS处理
                    old_buffer_len = len(sentence_buffer)
                    sentence_buffer = self._process_streaming_tts(
                        content, sentence_buffer, message_id
                    )
                    
                    # 如果缓冲区被清空，说明生成了一段TTS
                    if old_buffer_len > 0 and len(sentence_buffer) == 0:
                        tts_generated_count += 1
                    
                    # 流式返回给前端，标记为后台回复
                    if self.callback:
                        self.callback({
                            "role": "assistant", 
                            "content": accumulated_content,
                            "type": "streaming",
                            "message_id": message_id,
                            "is_complete": False,
                            "background_reply": True,  # 标记为后台回复
                            "original_query": user_query,
                            "request_id": request_id,
                            "tts_segments_generated": tts_generated_count  # 🎵 TTS片段数
                        })
            
            print(f"🚨 [DEBUG] LLM响应处理完成，总chunk数: {chunk_count}")
            # 🎵 处理流式TTS处理器中剩余的内容
            logger.info(f"🎵 后台RAG处理剩余内容进行TTS[{message_id}]")
            self.streaming_tts_processor.flush()
            tts_generated_count += 1
            
            # 发送完成信号
            if self.callback:
                self.callback({
                    "role": "assistant",
                    "content": accumulated_content,
                    "type": "streaming",
                    "message_id": message_id,
                    "is_complete": True,
                    "background_reply": True,
                    "original_query": user_query,
                    "request_id": request_id,
                    "tts_segments_generated": tts_generated_count  # 🎵 最终TTS片段数
                })
                print(f"🚨 [DEBUG] 完成信号已发送")
            
            # 🎵 流式TTS已经处理，无需额外检查
            logger.info(f"🔊 后台RAG流式TTS完成，共生成 {tts_generated_count} 个TTS片段")
            
            # 更新主对话历史
            self.dialogue.put(Message(role='assistant',
                                      tool_calls=[{"id": function_id, "function": {"arguments": json.dumps(function_arguments, ensure_ascii=False),
                                                                                   "name": function_name},
                                                   "type": 'function', "index": 0}]))
            self.dialogue.put(Message(role="tool", tool_call_id=function_id, content=tool_result))
            
            response_text = "".join(response_message) if response_message else ""
            self.dialogue.put(Message(role="assistant", content=response_text))
            self.dialogue.dump_dialogue()
            
            # 清理RAG上下文
            with self.rag_processing_lock:
                if request_id in self.rag_context_map:
                    del self.rag_context_map[request_id]
            
            logger.info(f"✅ 后台RAG处理完成[{request_id}]，回复长度: {len(response_text)}")
            
        except Exception as e:
            print(f"🚨 [DEBUG] 后台RAG处理异常: {e}")
            logger.error(f"❌ 后台RAG处理失败[{request_id}]: {e}")
            import traceback
            traceback.print_exc()



    def _generate_tts_parallel(self, text, sequence):
        """🚀 并行TTS生成函数（在线程池中执行）"""
        try:
            # 🔧 文本预处理和验证
            cleaned_text = self._clean_text_for_tts(text)
            if not cleaned_text:
                logger.info(f"文本清理后为空，跳过TTS生成[{sequence}]: '{text}'")
                return None
            
            logger.info(f"🔊 开始并行生成TTS[{sequence}]: {cleaned_text[:50]}...")
            
            # 简化的TTS生成，减少检查
            try:
                tts_file = self.tts.to_tts(cleaned_text)
                if tts_file and os.path.exists(tts_file):
                    # 读取音频文件并转换为base64
                    with open(tts_file, 'rb') as f:
                        audio_data = f.read()
                        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
                    
                    # 返回音频数据结构
                    result = {
                        "audio": audio_base64,
                        "text": cleaned_text,
                        "sequence": sequence,
                        "file_size": len(audio_data)
                    }
                    
                    logger.info(f"✅ TTS[{sequence}]并行生成完成: {len(cleaned_text)}字符, {len(audio_data)}字节")
                    return result
                else:
                    logger.error(f"❌ TTS[{sequence}]文件生成失败: {tts_file}")
                    return None
            except Exception as tts_e:
                logger.error(f"❌ TTS[{sequence}]引擎调用失败: {tts_e}")
                return None
            
        except Exception as e:
            logger.error(f"❌ TTS[{sequence}]并行生成出错: {e}")
            return None

    def _queue_tts_request(self, text, priority="normal"):
        """🚀 优化的并行TTS请求处理
        Args:
            text: TTS文本
            priority: 优先级 "high"(优先处理) / "normal"(按序播放)
        """
        # 生成TTS序号
        with self.tts_sequence_lock:
            if priority == "high":
                # 🔄 优化：高优先级不再强制中断，而是优先插入队列
                logger.info(f"🔄 高优先级TTS，优先处理")
                # 如果当前没有正在播放的音频，可以重置序号
                if not self.is_playing_audio:
                    self.tts_sequence = 0
                    self.next_play_sequence = 0
                    # 清理待播放的TTS（仅在没有播放时）
                    with self.tts_playback_lock:
                        self.completed_tts.clear()
                else:
                    # 正在播放时，高优先级任务插入到下一个位置
                    logger.info(f"🔄 当前正在播放，高优先级任务将在下一个位置播放")
                        
            sequence = self.tts_sequence
            self.tts_sequence += 1
        
        # 📊 记录TTS片段统计
        self._record_tts_segment(sequence, text)
        
        logger.info(f"🚀 并行提交TTS[{sequence}][{priority}]: {text[:50]}...")
        
        # 简化的任务提交
        try:
            future = self.executor.submit(self._generate_tts_parallel, text, sequence)
            self.tts_futures[sequence] = future
            
            # 监控Future完成情况（不阻塞）
            def monitor_future():
                try:
                    # 等待TTS生成完成
                    result = future.result(timeout=10)  # 10秒超时
                    if result:
                        # TTS生成完成，加入播放队列
                        with self.tts_playback_lock:
                            self.completed_tts[sequence] = result
                        logger.info(f"✅ TTS[{sequence}]生成完成，加入播放队列")
                    else:
                        logger.error(f"❌ TTS[{sequence}]生成失败")
                except Exception as e:
                    logger.error(f"❌ TTS[{sequence}]监控失败: {e}")
                finally:
                    # 清理Future引用
                    if sequence in self.tts_futures:
                        del self.tts_futures[sequence]
            
            # 在单独线程中监控，不阻塞主流程
            threading.Thread(target=monitor_future, daemon=True).start()
            
        except Exception as e:
            logger.error(f"❌ 无法提交TTS任务[{sequence}]: {e}")

    def _clean_text_for_tts(self, text):
        """🔧 清理和验证TTS文本"""
        if not text:
            return ""
        
        # 移除首尾空白
        cleaned = text.strip()
        
        # 🚫 跳过纯标点符号或过短的文本
        if len(cleaned) <= 1:
            return ""
        
        # 🔧 清理markdown格式符号
        import re
        # 移除加粗标记 **text** 或 __text__
        cleaned = re.sub(r'\*\*(.*?)\*\*', r'\1', cleaned)
        cleaned = re.sub(r'__(.*?)__', r'\1', cleaned)
        
        # 移除斜体标记 *text* 或 _text_
        cleaned = re.sub(r'\*(.*?)\*', r'\1', cleaned)
        cleaned = re.sub(r'_(.*?)_', r'\1', cleaned)
        
        # 移除删除线 ~~text~~
        cleaned = re.sub(r'~~(.*?)~~', r'\1', cleaned)
        
        # 移除行内代码 `code`
        cleaned = re.sub(r'`([^`]+)`', r'\1', cleaned)
        
        # 移除链接 [text](url)
        cleaned = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', cleaned)
        
        # 移除多余的井号标题符号
        cleaned = re.sub(r'^#+\s*', '', cleaned, flags=re.MULTILINE)
        
        # 移除多余的星号、下划线等符号
        cleaned = re.sub(r'[*_]{2,}', '', cleaned)
        
        # 🚫 跳过纯标点符号的片段
        punctuation_only = all(c in '，。！？；：、（）【】""''《》·…—' for c in cleaned)
        if punctuation_only:
            return ""
        
        # ✂️ 替换可能导致问题的特殊字符
        replacements = {
            '…': '...',  # 省略号标准化
            '—': '-',    # 长横线标准化
            '"': '"',    # 引号标准化
            '"': '"',
            ''': "'",
            ''': "'",
        }
        
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        
        # 🔍 确保有足够的实际内容（不只是标点）
        actual_content = ''.join(c for c in cleaned if c.isalnum() or c in ' ')
        if len(actual_content.strip()) < 2:
            return ""
        
        return cleaned



    def audio_playback_finished(self):
        """🚀 前端音频播放完成时调用，恢复VAD检测（并行TTS版本）"""
        if self.is_playing_audio:
            logger.info("🔊 前端音频播放完成")
            self.is_playing_audio = False
            
            # 只有在没有异步处理时才恢复VAD监听
            if not self.is_async_processing:
                logger.info("✅ 音频播放完成，恢复VAD检测")
                self.vad_start = True
                self._notify_vad_status("listening")
            else:
                logger.info("🚫 音频播放完成，但异步处理中，VAD将在异步处理完成后恢复")
        else:
            logger.warning("🔊 收到音频播放完成通知，但当前不在播放状态")

    def shutdown(self):
        """关闭所有资源，确保程序安全退出"""
        logger.info("🔄 开始关闭Robot...")
        self.stop_event.set()
        
        # 简化的资源清理
        try:
            self.executor.shutdown(wait=True)
            self.recorder.stop_recording()
            self.player.shutdown()
        except Exception as e:
            logger.error(f"⚠️ 关闭资源时出错: {e}")
        
        logger.info("✅ Robot关闭完成")

    def start_recording_and_vad(self):
        # 开始监听语音流
        self.recorder.start_recording(self.audio_queue)
        logger.info("Started recording.")
        # vad 实时识别
        self._stream_vad()
        # 🚀 并行TTS处理器
        self._parallel_tts_processor()
        # 异步任务结果处理器
        self._async_task_processor()
        # 启动TaskManager的任务处理器
        self.task_manager.process_task()
        # 通知VAD已启动
        self._notify_vad_status("listening")

    def _duplex(self):#同时处理输入和输出
        # 处理识别结果
        data = self.vad_queue.get()
        
        # 🔄 关键修复：在VAD暂停时（播放音频时）彻底停止处理
        if not self.vad_start:
            # VAD暂停时，不处理任何语音相关逻辑，直接返回
            return True
        
        # 识别到vad开始
        if self.vad_start:
            self.speech.append(data)
        vad_status = data.get("vad_statue")
        
        # 空闲的时候，取出耗时任务进行播放（已废弃，现在使用流式TTS）
        # if not self.task_queue.empty() and  not self.vad_start and vad_status is None \
        #         and not self.player.get_playing_status() and self.chat_lock is False:
        #     result = self.task_queue.get()
        #     future = self.executor.submit(self.speak_and_play, result.response)
        #     self.tts_queue.put(future)

        """ 语音唤醒
        if time.time() - self.start_time>=60:
            self.silence_status = True

        if self.silence_status:
            return
        """
        if vad_status is None:
            return
        if "start" in vad_status:
            # 通知检测到语音开始
            self._notify_vad_status("start")
            
            # 🚫 增强条件：在播放音频、处理中或异步处理中都拒绝新输入
            if self.player.get_playing_status() or self.chat_lock is True or self.is_playing_audio or self.is_async_processing:
                logger.info("🔊 正在播放音频、处理中或异步处理中，忽略语音输入")
                return
            else:  # 没有播放，正常处理
                self.vad_start = True
                self.speech.append(data)
        elif "end" in vad_status and len(self.speech) > 0:
            # 通知语音结束
            self._notify_vad_status("end")
            
            # 🔄 更新用户活动时间
            self.last_user_activity = time.time()
            
            try:
                logger.debug(f"语音包的长度：{len(self.speech)}")
                self.vad_start = False
                
                # 通知开始处理
                self._notify_vad_status("processing")
                
                voice_data = [d["voice"] for d in self.speech]
                text, tmpfile = self.asr.recognizer(voice_data)
                self.speech = []
            except Exception as e:
                self.vad_start = False
                self.speech = []
                logger.error(f"ASR识别出错: {e}")
                self._notify_vad_status("listening")  # 恢复监听状态
                return
            if not text.strip():
                logger.debug("识别结果为空，跳过处理。")
                self._notify_vad_status("listening")  # 恢复监听状态
                return

            logger.debug(f"ASR识别结果: {text}")
            if self.callback:
                self.callback({"role": "user", "content": str(text)})
            self.executor.submit(self.chat, text)
        return True

    def run(self):
        try:
            self.start_recording_and_vad()  # 监听语音流
            while not self.stop_event.is_set():
                self._duplex()  # 双工处理
        except KeyboardInterrupt:
            logger.info("Received KeyboardInterrupt. Exiting...")
        finally:
            self.shutdown()



    def _process_streaming_tts(self, content, sentence_buffer, message_id, min_chars=12):
        """🚀 两段式流式TTS处理
        策略：
        1. 第一段：检测到第一个完整句子立即生成TTS（快速响应）
        2. 第二段：等LLM完成后，剩余内容作为一个整体生成TTS
        
        Args:
            content: 当前收到的内容块
            sentence_buffer: 句子缓冲区
            message_id: 消息ID
            min_chars: 最小字符数阈值
        Returns:
            updated_sentence_buffer: 更新后的句子缓冲区
        """
        # 🎵 使用新的两段式TTS处理器
        self.streaming_tts_processor.add_content(content)
        
        # 向后兼容：返回空字符串表示缓冲区已被处理
        return ""

    def _start_timing_stats(self, conversation_id):
        """📊 开始时间统计"""
        current_time = time.time()
        self.timing_stats = {
            "llm_start_time": current_time,
            "first_token_time": None,
            "first_tts_time": None,
            "first_audio_time": None,
            "tts_segments": [],
            "total_response_time": None,
            "conversation_id": conversation_id
        }
        logger.info(f"📊 开始时间统计[{conversation_id}]")

    def _record_first_token(self):
        """📊 记录首个token时间"""
        if self.timing_stats["first_token_time"] is None:
            self.timing_stats["first_token_time"] = time.time()
            ttft = self.timing_stats["first_token_time"] - self.timing_stats["llm_start_time"]
            logger.info(f"⚡ 首token时间(TTFT): {ttft:.3f}秒")

    def _record_tts_segment(self, sequence, text, start_time=None):
        """📊 记录TTS片段统计"""
        current_time = time.time()
        
        # 记录首个TTS时间
        if self.timing_stats["first_tts_time"] is None:
            self.timing_stats["first_tts_time"] = current_time
            time_to_first_tts = current_time - self.timing_stats["llm_start_time"]
            logger.info(f"🎵 首TTS时间(TTTS): {time_to_first_tts:.3f}秒")
        
        # 记录TTS片段信息
        tts_info = {
            "sequence": sequence,
            "text": text,
            "start_time": start_time or current_time,
            "length": len(text),
            "submit_time": current_time
        }
        self.timing_stats["tts_segments"].append(tts_info)

    def _record_first_audio(self):
        """📊 记录首个音频播放时间"""
        if self.timing_stats["first_audio_time"] is None:
            self.timing_stats["first_audio_time"] = time.time()
            time_to_first_audio = self.timing_stats["first_audio_time"] - self.timing_stats["llm_start_time"]
            logger.info(f"🔊 首音频时间(TTA): {time_to_first_audio:.3f}秒")

    def _finalize_timing_stats(self):
        """📊 完成时间统计并输出报告"""
        if self.timing_stats["llm_start_time"] is None:
            return
        
        current_time = time.time()
        self.timing_stats["total_response_time"] = current_time
        
        # 计算各项指标
        total_time = current_time - self.timing_stats["llm_start_time"]
        ttft = (self.timing_stats["first_token_time"] - self.timing_stats["llm_start_time"]) if self.timing_stats["first_token_time"] else 0
        ttts = (self.timing_stats["first_tts_time"] - self.timing_stats["llm_start_time"]) if self.timing_stats["first_tts_time"] else 0
        tta = (self.timing_stats["first_audio_time"] - self.timing_stats["llm_start_time"]) if self.timing_stats["first_audio_time"] else 0
        
        # 输出详细报告
        logger.info("=" * 60)
        logger.info(f"📊 时间统计报告 [{self.timing_stats['conversation_id']}]")
        logger.info("=" * 60)
        logger.info(f"⚡ 首token延迟(TTFT): {ttft:.3f}秒")
        logger.info(f"🎵 首TTS延迟(TTTS): {ttts:.3f}秒")
        logger.info(f"🔊 首音频延迟(TTA): {tta:.3f}秒")
        logger.info(f"📝 TTS片段总数: {len(self.timing_stats['tts_segments'])}个")
        logger.info(f"⏱️ 总响应时间: {total_time:.3f}秒")
        
        if self.timing_stats["tts_segments"]:
            # TTS片段详情
            logger.info("-" * 40)
            logger.info("🎵 TTS片段详情:")
            for i, segment in enumerate(self.timing_stats["tts_segments"]):
                submit_delay = segment["submit_time"] - self.timing_stats["llm_start_time"]
                logger.info(f"  [{i+1}] 序号{segment['sequence']}: {segment['length']}字符, 提交时间+{submit_delay:.3f}s")
        
        # 性能评估
        logger.info("-" * 40)
        if tta < 2.0:
            logger.info("🎉 优秀! 首音频延迟 < 2秒")
        elif tta < 3.0:
            logger.info("✅ 良好! 首音频延迟 < 3秒")
        elif tta < 5.0:
            logger.info("⚠️ 一般, 首音频延迟 < 5秒")
        else:
            logger.info("🐌 需优化, 首音频延迟 > 5秒")
        
        logger.info("=" * 60)

    def chat_tool(self, query):
        logger.info(f"🚀 chat_tool 函数被调用，query: {query}")
        
        # 📊 开始时间统计
        conversation_id = f"tool_{int(time.time())}"
        self._start_timing_stats(conversation_id)
        
        
        
        # 🎵 清空流式TTS处理器缓冲区，开始新对话
        self.streaming_tts_processor.clear_buffer()
        
        try:
            # 调用LLM进行工具调用处理
            try:
                start_time = time.time()  # 记录开始时间
                functions_list = self.task_manager.get_functions()
                logger.info(f"🚀 开始调用LLM.response_call，functions_call数量: {len(functions_list) if functions_list else 0}")
                llm_responses = self.llm.response_call(self.dialogue.get_llm_dialogue(), functions_call=functions_list)
                logger.info(f"🚀 LLM.response_call 调用成功，获得流式响应")
            except Exception as e:
                logger.error(f"LLM 处理出错 {query}: {e}")
                return []

            tool_call_flag = False
            response_message = []
            accumulated_content = ""  # 累积的完整内容
            sentence_buffer = ""  # 🎵 新增：句子缓冲区，用于流式TTS
            message_id = str(uuid.uuid4())  # 为这条消息生成唯一ID
            tts_generated_count = 0  # 🎵 记录已生成的TTS片段数量
            
            # tool call 参数
            function_name = None
            function_id = None
            function_arguments = ""
            content_arguments = ""
            first_token = True  # 📊 首token标记
            
            for chunk in llm_responses:
                content, tools_call = chunk
                if content is not None and len(content)>0:
                    if len(response_message)<=0 and content=="```":
                        tool_call_flag = True
                if tools_call is not None:
                    tool_call_flag = True
                    if tools_call[0].id is not None:
                        function_id = tools_call[0].id
                    if tools_call[0].function.name is not None:
                        function_name = tools_call[0].function.name
                    if tools_call[0].function.arguments is not None:
                        function_arguments += tools_call[0].function.arguments
                if content is not None and len(content) > 0:
                    # 📊 记录首个token时间
                    if first_token:
                        self._record_first_token()
                        first_token = False
                        
                    if tool_call_flag:
                        content_arguments+=content
                    else:
                        response_message.append(content)
                        accumulated_content += content  # 累积内容
                        
                        # 🎵 关键改进：在这里进行流式TTS处理
                        old_buffer_len = len(sentence_buffer)
                        sentence_buffer = self._process_streaming_tts(
                            content, sentence_buffer, message_id
                        )
                        
                        # 如果缓冲区被清空，说明生成了一段TTS
                        if old_buffer_len > 0 and len(sentence_buffer) == 0:
                            tts_generated_count += 1
                        
                        end_time = time.time()  # 记录结束时间
                        logger.debug(f"大模型返回时间时间: {end_time - start_time} 秒, 生成token={content}")
                        
                        # 流式返回累积的完整内容给前端
                        if self.callback:
                            self.callback({
                                "role": "assistant", 
                                "content": accumulated_content,  # 发送累积的完整内容
                                "type": "streaming",
                                "message_id": message_id,  # 添加消息ID
                                "is_complete": False,
                                "tts_segments_generated": tts_generated_count  # 🎵 告知前端已生成的TTS片段数
                            })

            # 🎵 处理流式TTS处理器中剩余的内容
            if not tool_call_flag:
                logger.info(f"🎵 处理剩余内容进行TTS[{message_id}]")
                self.streaming_tts_processor.flush()
                tts_generated_count += 1
                


            if not tool_call_flag:
                logger.info(f"📝 普通回复，长度: {len(response_message)}, TTS片段数: {tts_generated_count}")
                
                # 发送完成信号
                if self.callback:
                    self.callback({
                        "role": "assistant",
                        "content": accumulated_content,  # 发送最终完整内容
                        "type": "streaming",
                        "message_id": message_id,  # 同样的消息ID
                        "is_complete": True,  # 标识完成
                        "tts_segments_generated": tts_generated_count  # 🎵 最终TTS片段数
                    })
                
                # 🎵 返回流式TTS标志，告知调用方已经处理了TTS
                return {"streaming_tts_handled": True, "tts_segments": tts_generated_count, "messages": response_message}
            else:
                logger.info(f"🔧 检测到工具调用，function_name={function_name}")
                
                # 通知前端工具调用开始
                if self.callback:
                    # 发送工具调用开始消息
                    self.callback({
                        "type": "tool_calling",
                        "tool_name": function_name,
                        "arguments": function_arguments if isinstance(function_arguments, dict) else {}
                    })
                
                # 处理函数调用
                if function_id is None:
                    a = extract_json_from_string(content_arguments)
                    if a is not None:
                        content_arguments_json = json.loads(a)
                        function_name = content_arguments_json["function_name"]
                        function_arguments = json.dumps(content_arguments_json["args"], ensure_ascii=False)
                        function_id = str(uuid.uuid4().hex)
                    else:
                        logger.error("无法解析工具调用参数")
                        return []
                
                # 确保function_arguments是字典类型
                if isinstance(function_arguments, str):
                    try:
                        function_arguments = json.loads(function_arguments)
                    except json.JSONDecodeError as e:
                        logger.error(f"解析function_arguments失败: {function_arguments}, 错误: {e}")
                        return []
                
                logger.info(f"function_name={function_name}, function_id={function_id}, function_arguments={function_arguments}")
                # 调用工具
                result = self.task_manager.tool_call(function_name, function_arguments)
                
                print(f"🚨 [DEBUG] 工具调用结果: result.action={result.action}, Action.REQLLM={Action.REQLLM}")
                print(f"🚨 [DEBUG] result.action类型: {type(result.action)}, Action.REQLLM类型: {type(Action.REQLLM)}")
                print(f"🚨 [DEBUG] result.action == Action.REQLLM: {result.action == Action.REQLLM}")
                
                if result.action == Action.NOTFOUND: # = (0, "没有找到函数")
                    logger.error(f"没有找到函数{function_name}")
                    
                    # 通知前端工具调用失败
                    if self.callback:
                        self.callback({
                            "type": "tool_result",
                            "tool_name": function_name,
                            "success": False,
                            "error": f"未找到工具: {function_name}"
                        })
                    return []
                elif result.action == Action.NONE: # = (1,  "啥也不干")
                    logger.info("工具调用完成，无需响应")
                    
                    # 通知前端工具调用完成
                    if self.callback:
                        self.callback({
                            "type": "tool_result",
                            "tool_name": function_name,
                            "success": True,
                            "result": "工具执行完成（无返回结果）"
                        })
                    return []
                elif result.action == Action.RESPONSE: # = (2, "直接回复")
                    logger.info(f"工具调用完成，直接回复: {result.response}")
                    
                    # 通知前端工具调用结果
                    if self.callback:
                        self.callback({
                            "type": "tool_result",
                            "tool_name": function_name,
                            "success": True,
                            "result": result.response
                        })
                    
                    # ⚠️ 注意：这里不再生成TTS，返回标记让调用方处理
                    # 对工具回复生成完整TTS
                    # if result.response and result.response.strip():
                    #     self._generate_complete_tts(result.response.strip())
                    

                    return {"tts_needed": True, "content": result.response, "messages": [result.response]}
                elif result.action == Action.REQLLM: # = (3, "调用函数后再请求llm生成回复")
                    logger.info("🔄 工具调用完成，使用新的后台RAG处理机制")
                    print("🚨 [DEBUG] Action.REQLLM 被触发！开始后台RAG处理")
                    
                    # 🚀 立即给用户反馈，启动后台RAG处理
                    immediate_response = f"正在为你查询{function_arguments.get('keyword', '相关内容')}，稍等片刻..."
                    response_message = [immediate_response]
                    
                    # 发送立即响应给前端
                    message_id = str(uuid.uuid4())
                    if self.callback:
                        self.callback({
                            "role": "assistant",
                            "content": immediate_response,
                            "type": "streaming",
                            "message_id": message_id,
                            "is_complete": True
                        })
                    
                    # 🎵 为立即响应生成TTS
                    logger.info(f"🔊 RAG立即响应：将TTS请求加入队列")
                    self._queue_tts_request(immediate_response, priority="normal")
                    
                    # 🔄 将RAG结果放入新的后台处理队列
                    rag_task = {
                        "request_id": str(uuid.uuid4()),
                        "function_name": function_name,
                        "function_id": function_id,
                        "function_arguments": function_arguments,
                        "tool_result": result.result,
                        "user_query": query,
                        "timestamp": time.time()
                    }
                    
                    # 保存RAG上下文
                    with self.rag_processing_lock:
                        self.rag_context_map[rag_task["request_id"]] = rag_task
                    
                    # 放入后台处理队列
                    self.pending_rag_requests.put(rag_task)
                    print(f"🚨 [DEBUG] RAG任务已放入队列！request_id={rag_task['request_id']}")
                    print(f"🚨 [DEBUG] 队列大小: {self.pending_rag_requests.qsize()}")
                    logger.info(f"📋 RAG任务已加入新的后台处理队列[{rag_task['request_id']}]，VAD保持活跃")
                    logger.info(f"🔍 后台RAG队列当前大小: {self.pending_rag_requests.qsize()}")
                    logger.info(f"🔍 RAG任务详情: 工具={function_name}, 查询={query}, 结果长度={len(result.result) if result.result else 0}")
                    
                    # 通知前端工具调用结果
                    if self.callback:
                        self.callback({
                            "type": "tool_result",
                            "tool_name": function_name,
                            "success": True,
                            "result": "已启动后台查询",
                            "background": True,
                            "request_id": rag_task["request_id"]
                        })
                    
                    # 🔄 关键：不暂停VAD，用户可以立即继续对话
                    logger.info("✅ 新RAG机制：查询启动完成，VAD保持活跃，用户可以继续对话")
                    
                    return response_message
                elif result.action == Action.ADDSYSTEM: # = (4, "添加系统prompt到对话中去")
                    self.dialogue.put(Message(**result.result))
                    return []
                elif result.action == Action.ADDSYSTEMSPEAK: # = (5, "添加系统prompt到对话中去&主动说话")
                    
                    # 通知前端工具调用结果
                    if self.callback:
                        self.callback({
                            "type": "tool_result",
                            "tool_name": function_name,
                            "success": True,
                            "result": result.response  # 这种情况使用response
                        })
                    
                    self.dialogue.put(Message(role='assistant',
                                              tool_calls=[{"id": function_id, "function": {
                                                  "arguments": json.dumps(function_arguments, ensure_ascii=False),
                                                  "name": function_name},
                                                           "type": 'function', "index": 0}]))

                    self.dialogue.put(Message(role="tool", tool_call_id=function_id, content=result.response))
                    self.dialogue.put(Message(**result.result))
                    self.dialogue.put(Message(role="user", content="ok"))
                    
                    # ✅ 关键修复：让LLM基于工具结果生成回复，而不是重新处理原始查询
                    logger.info("🔄 ADDSYSTEMSPEAK开始基于工具结果生成LLM回复")
                    try:
                        llm_responses = self.llm.response_call(self.dialogue.get_llm_dialogue(), functions_call=[])  # 不再传递functions_call，避免重复工具调用
                        
                        response_message = []
                        accumulated_content = ""
                        sentence_buffer = ""  # 🎵 流式TTS缓冲区
                        message_id = str(uuid.uuid4())
                        tts_generated_count = 0  # 🎵 TTS片段计数
                        
                        for chunk in llm_responses:
                            content, tools_call = chunk
                            if content is not None and len(content) > 0:
                                response_message.append(content)
                                accumulated_content += content
                                
                                # 🎵 ADDSYSTEMSPEAK也进行流式TTS处理
                                old_buffer_len = len(sentence_buffer)
                                sentence_buffer = self._process_streaming_tts(
                                    content, sentence_buffer, message_id
                                )
                                
                                # 如果缓冲区被清空，说明生成了一段TTS
                                if old_buffer_len > 0 and len(sentence_buffer) == 0:
                                    tts_generated_count += 1
                                
                                # 流式返回累积的完整内容给前端
                                if self.callback:
                                    self.callback({
                                        "role": "assistant", 
                                        "content": accumulated_content,
                                        "type": "streaming",
                                        "message_id": message_id,
                                        "is_complete": False,
                                        "tts_segments_generated": tts_generated_count  # 🎵 TTS片段数
                                    })
                        
                        # 🎵 处理流式TTS处理器中剩余的内容
                        logger.info(f"🎵 ADDSYSTEMSPEAK处理剩余内容进行TTS[{message_id}]")
                        self.streaming_tts_processor.flush()
                        tts_generated_count += 1
                        
                        # 发送完成信号
                        if self.callback:
                            self.callback({
                                "role": "assistant",
                                "content": accumulated_content,
                                "type": "streaming",
                                "message_id": message_id,
                                "is_complete": True,
                                "tts_segments_generated": tts_generated_count  # 🎵 最终TTS片段数
                            })
                        
                        logger.info(f"🔄 ADDSYSTEMSPEAK递归调用完成，生成回复长度: {len(accumulated_content)}, TTS片段数: {tts_generated_count}")
                        # 🎵 返回流式TTS标志
                        return {"streaming_tts_handled": True, "tts_segments": tts_generated_count, "messages": response_message}
                        
                    except Exception as e:
                        logger.error(f"ADDSYSTEMSPEAK递归调用LLM失败: {e}")
                        return []
                else:
                    logger.error(f"not found action type: {result.action}")
                    return []
                    
        except Exception as e:
            logger.error(f"❌ chat_tool函数出错: {e}")
            
            # 如果是在工具调用过程中出错，通知前端
            if 'function_name' in locals() and function_name and self.callback:
                self.callback({
                    "type": "tool_result",
                    "tool_name": function_name,
                    "success": False,
                    "error": f"工具调用过程中出错: {str(e)}"
                })
            
            import traceback
            traceback.print_exc()
            return []

    def chat(self, query):
        try:
            # 📊 开始时间统计
            conversation_id = f"chat_{int(time.time())}"
            self._start_timing_stats(conversation_id)
            

            
            # 🎵 清空流式TTS处理器缓冲区，开始新对话
            self.streaming_tts_processor.clear_buffer()
            
            # 直接进行正常的对话流程，RAG通过工具调用处理
            self.dialogue.put(Message(role="user", content=query))
            response_message = []
            accumulated_content = ""  # 累积的完整内容
            message_id = str(uuid.uuid4())  # 为这条消息生成唯一ID
            self.chat_lock = True
            tts_content = ""  # 用于TTS的内容
            
            logger.info(f"🎯 开始处理对话: {query}")
            
            if self.start_task_mode:
                logger.info(f"🔧 工具模式处理用户输入: {query}")
                chat_tool_result = self.chat_tool(query)
                
                logger.info(f"🔍 chat_tool返回结果类型: {type(chat_tool_result)}, 内容: {chat_tool_result}")
                
                # 🎵 处理chat_tool的返回结果，考虑流式TTS情况
                if isinstance(chat_tool_result, dict):
                    if "streaming_tts_handled" in chat_tool_result:
                        # 🎵 流式TTS已经处理完成
                        response_message = chat_tool_result["messages"]
                        tts_segments = chat_tool_result.get("tts_segments", 0)
                        tts_content = ""  # 设为空，避免重复TTS生成
                        logger.info(f"🎵 工具模式：流式TTS已处理完成，共 {tts_segments} 个TTS片段")
                    elif "tts_needed" in chat_tool_result:
                        # 这是需要TTS的工具回复（旧逻辑兼容）
                        response_message = chat_tool_result["messages"]
                        tts_content = chat_tool_result["content"]
                        logger.info(f"🔊 工具模式：需要为内容生成TTS: {tts_content[:50]}...")
                    else:
                        response_message = []
                        tts_content = ""
                        logger.info("🔧 工具模式：特殊返回格式，无需生成TTS")
                elif isinstance(chat_tool_result, list):
                    # 这是普通的response_message列表（可能是旧版本或特殊情况）
                    response_message = chat_tool_result
                    tts_content = "".join(response_message) if response_message else ""
                    if tts_content.strip():
                        logger.info(f"🔊 工具模式：需要为普通回复生成TTS: {tts_content[:50]}...")
                else:
                    response_message = []
                    tts_content = ""
                    logger.info("🔧 工具模式：无需生成TTS")
                    
            else:
                logger.info(f"💬 普通对话模式处理用户输入: {query}")
                # 🎵 普通对话模式也使用流式TTS
                sentence_buffer = ""  # 句子缓冲区
                tts_generated_count = 0  # TTS片段计数
                
                # 提交 LLM 任务
                try:
                    start_time = time.time()  # 记录开始时间
                    llm_responses = self.llm.response(self.dialogue.get_llm_dialogue())
                except Exception as e:
                    self.chat_lock = False
                    logger.error(f"LLM 处理出错 {query}: {e}")
                    return None
                # 🎵 流式处理LLM响应，边接收边生成TTS
                first_token = True
                for content in llm_responses:
                    # 📊 记录首个token时间
                    if first_token:
                        self._record_first_token()
                        first_token = False
                        
                    response_message.append(content)
                    accumulated_content += content  # 累积内容
                    
                    # 🎵 关键改进：普通对话也进行流式TTS处理
                    old_buffer_len = len(sentence_buffer)
                    sentence_buffer = self._process_streaming_tts(
                        content, sentence_buffer, message_id
                    )
                    
                    # 如果缓冲区被清空，说明生成了一段TTS
                    if old_buffer_len > 0 and len(sentence_buffer) == 0:
                        tts_generated_count += 1
                    
                    end_time = time.time()  # 记录结束时间
                    logger.debug(f"大模型返回时间时间: {end_time - start_time} 秒, 生成token={content}")
                    
                    # 流式返回累积的完整内容给前端
                    if self.callback:
                        self.callback({
                            "role": "assistant", 
                            "content": accumulated_content,  # 发送累积的完整内容
                            "type": "streaming",
                            "message_id": message_id,  # 添加消息ID
                            "is_complete": False,
                            "tts_segments_generated": tts_generated_count  # 🎵 TTS片段数
                        })

                # 🎵 处理流式TTS处理器中剩余的内容
                logger.info(f"🎵 普通对话处理剩余内容进行TTS[{message_id}]")
                self.streaming_tts_processor.flush()
                tts_generated_count += 1
                
                # 发送完成信号
                if self.callback:
                    self.callback({
                        "role": "assistant",
                        "content": accumulated_content,  # 发送最终完整内容
                        "type": "streaming",
                        "message_id": message_id,  # 同样的消息ID
                        "is_complete": True,  # 标识完成
                        "tts_segments_generated": tts_generated_count  # 🎵 最终TTS片段数
                    })

                # 🎵 普通模式已经通过流式TTS处理，无需再次生成
                tts_content = ""  # 设为空，避免重复TTS生成
                logger.info(f"💬 普通对话流式TTS完成，共生成 {tts_generated_count} 个TTS片段")

            # 🔊 统一的TTS生成逻辑：无论哪种模式，只在这里生成一次TTS
            logger.info(f"📊 TTS决策: tts_content长度={len(tts_content) if tts_content else 0}, 内容='{tts_content[:30] if tts_content else 'None'}...'")
            
            tts_generated = False  # 标记是否生成了TTS
            if tts_content and tts_content.strip():
                logger.info(f"🔊 统一TTS生成: {len(tts_content)} 个字符")
                # 🎵 使用队列管理TTS，确保不会重复播放
                self._queue_tts_request(tts_content.strip(), priority="normal")  # 正常对话使用normal优先级
                tts_generated = True
            else:
                logger.info("🔇 无需生成TTS：内容为空")

            self.chat_lock = False
            # 更新对话
            response_text = "".join(response_message) if response_message else ""
            logger.info(f"✅ 对话处理完成，回复长度: {len(response_text)}")
            
            self.dialogue.put(Message(role="assistant", content=response_text))
            self.dialogue.dump_dialogue()
            logger.debug(json.dumps(self.dialogue.get_llm_dialogue(), indent=4, ensure_ascii=False))
            
            # 📊 完成时间统计
            self._finalize_timing_stats()
            
            # 🔄 无论是否生成TTS，都需要检查和结束TTS会话
            if not tts_generated:
                logger.info("🎤 无TTS播放，立即恢复VAD监听状态")
                self.vad_start = True
                self._notify_vad_status("listening")
            else:
                logger.info("🔊 TTS已生成，VAD状态将在音频播放完成后恢复")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ chat函数出错: {e}")
            import traceback
            traceback.print_exc()
            self.chat_lock = False
            # ✅ 异常时恢复VAD状态，但要检查是否正在播放音频
            if not self.is_playing_audio and not self.is_async_processing:
                logger.info("🎤 异常恢复：恢复VAD监听状态")
                self.vad_start = True
                self._notify_vad_status("listening")
            else:
                logger.info("🔊 异常恢复：音频正在播放或异步处理中，VAD状态将稍后恢复")
            return False


if __name__ == "__main__":
    # Create the parser
    parser = argparse.ArgumentParser(description="辉仔机器人")

    # Add arguments
    parser.add_argument('config_path', type=str, help="配置文件", default=None)

    # Parse arguments
    args = parser.parse_args()
    config_path = args.config_path

    # 创建 Robot 实例并运行
    robot = Robot(config_path)
    robot.run()
