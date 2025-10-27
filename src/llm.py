from abc import ABC, abstractmethod
import openai
import logging
import httpx
import json
import asyncio
from typing import Generator, Tuple, Any, Optional, AsyncGenerator
import time


logger = logging.getLogger(__name__)


class LLM(ABC):
    @abstractmethod
    def response(self, dialogue):
        pass


class OpenAILLM(LLM):
    def __init__(self, config):
        self.model_name = config.get("model_name")
        self.api_key = config.get("api_key")
        self.base_url = config.get("url")
        self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)

    def response(self, dialogue):
        try:
            responses = self.client.chat.completions.create(  #) ChatCompletion.create(
                model=self.model_name,
                messages=dialogue,
                stream=True,
                response_format={"type": "text"}  # 🔧 强制纯文本输出，避免markdown格式
            )
            for chunk in responses:
                yield chunk.choices[0].delta.content
                #yield chunk.choices[0].delta.get("content", "")
        except Exception as e:
            logger.error(f"Error in response generation: {e}")

    def response_call(self, dialogue, functions_call):
        try:
            responses = self.client.chat.completions.create(  #) ChatCompletion.create(
                model=self.model_name,
                messages=dialogue,
                stream=True,
                tools=functions_call,
                response_format={"type": "text"}  # 🔧 强制纯文本输出，避免markdown格式
            )
            #print(responses)
            for chunk in responses:
                yield chunk.choices[0].delta.content, chunk.choices[0].delta.tool_calls
                #yield chunk.choices[0].delta.get("content", "")
        except Exception as e:
            logger.error(f"Error in response generation: {e}")


class OllamaLLM(LLM):
    def __init__(self, config):
        self.model_name = config.get("model_name", "llama2")  # 默认使用llama2模型
        self.base_url = config.get("url", "http://localhost:11434")  # 默认Ollama地址
        self.temperature = config.get("temperature", 0.7)
        self.top_p = config.get("top_p", 0.9)
        self.top_k = config.get("top_k", 40)
        self.num_ctx = config.get("num_ctx", 4096)  # 上下文窗口大小
        self.timeout = config.get("timeout", 60)  # 增加超时时间到60秒
        self.max_retries = config.get("max_retries", 3)  # 最大重试次数
        
        # 初始化后检查连接
        self.health_check()

    def health_check(self):
        """检查Ollama服务连接和模型可用性"""
        try:
            logger.info(f"🔍 检查Ollama连接: {self.base_url}")
            
            # 简单的连接检查
            response = httpx.get(f"{self.base_url}/api/tags", timeout=10.0)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [model.get("name", "") for model in models]
                logger.info(f"✅ Ollama服务正常，可用模型: {model_names}")
                
                # 检查指定模型是否存在
                if any(self.model_name in name for name in model_names):
                    logger.info(f"✅ 模型 {self.model_name} 可用")
                else:
                    logger.warning(f"⚠️ 模型 {self.model_name} 未找到")
            else:
                logger.error(f"❌ Ollama服务响应异常: {response.status_code}")
                    
        except httpx.ConnectError:
            logger.error(f"❌ 无法连接到Ollama服务 {self.base_url}")
            logger.error("请确保Ollama已启动: ollama serve")
        except Exception as e:
            logger.error(f"❌ Ollama健康检查异常: {e}")

    def _format_messages(self, dialogue):
        """将OpenAI格式的对话转换为Ollama格式"""
        formatted_messages = []
        for msg in dialogue:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                formatted_messages.append({"role": "system", "content": content})
            elif role == "user":
                formatted_messages.append({"role": "user", "content": content})
            elif role == "assistant":
                formatted_messages.append({"role": "assistant", "content": content})
        return formatted_messages



    def response(self, dialogue):
        """生成流式响应"""
        try:
            formatted_messages = self._format_messages(dialogue)
            
            # 构建请求数据
            data = {
                "model": self.model_name,
                "messages": formatted_messages,
                "stream": True,  # 保持流式请求
                "options": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": self.top_k,
                    "num_ctx": self.num_ctx
                }
            }

            logger.info(f"🔗 Ollama流式请求: {self.base_url}/api/chat")
            
            # 使用简化的流式处理
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream(
                    "POST",
                    f"{self.base_url}/api/chat",
                    json=data,
                    headers={"Content-Type": "application/json"}
                ) as response:
                    if response.status_code != 200:
                        error_msg = f"Ollama API错误: {response.status_code}"
                        logger.error(error_msg)
                        yield error_msg
                        return

                    # 流式处理响应
                    for line in response.iter_lines():
                        if line.strip():
                            try:
                                chunk = json.loads(line)
                                
                                if "message" in chunk:
                                    message = chunk["message"]
                                    content = message.get("content", "")
                                    if content:  # 只返回非空内容
                                        yield content
                                        
                                elif chunk.get("done", False):
                                    logger.info("✅ Ollama流式响应完成")
                                    return
                                    
                                elif "error" in chunk:
                                    error_msg = f"Ollama错误: {chunk['error']}"
                                    logger.error(error_msg)
                                    yield error_msg
                                    return
                                    
                            except json.JSONDecodeError as e:
                                logger.debug(f"JSON解析错误: {e}")
                                continue

        except httpx.TimeoutException:
            logger.error("Ollama请求超时")
            yield "请求超时，请检查Ollama服务状态"
        except httpx.ConnectError:
            logger.error("无法连接到Ollama服务")
            yield "无法连接到Ollama服务，请确保服务正在运行"  
        except Exception as e:
            error_msg = f"Ollama响应生成错误: {str(e)}"
            logger.error(error_msg)
            yield error_msg

    def response_call(self, dialogue, functions_call):
        """生成带函数调用的流式响应"""
        try:
            formatted_messages = self._format_messages(dialogue)
            
            # 构建请求数据
            data = {
                "model": self.model_name,
                "messages": formatted_messages,
                "stream": True,
                "tools": functions_call,  # 添加工具调用
                "options": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": self.top_k,
                    "num_ctx": self.num_ctx
                }
            }

            logger.info(f"🔧 Ollama工具调用请求: 工具数: {len(functions_call) if functions_call else 0}")
            
            # 使用简化的流式处理
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream(
                    "POST",
                    f"{self.base_url}/api/chat",
                    json=data,
                    headers={"Content-Type": "application/json"}
                ) as response:
                    if response.status_code != 200:
                        error_msg = f"Ollama API错误: {response.status_code}"
                        logger.error(error_msg)
                        yield error_msg, None
                        return

                    # 流式处理响应
                    for line in response.iter_lines():
                        if line.strip():
                            try:
                                chunk = json.loads(line)
                                
                                if "message" in chunk:
                                    message = chunk["message"]
                                    content = message.get("content", "")
                                    tool_calls = message.get("tool_calls", None)
                                    
                                    # 返回内容和工具调用
                                    if content or tool_calls:
                                        yield content, tool_calls
                                        
                                elif chunk.get("done", False):
                                    logger.info("✅ Ollama工具调用响应完成")
                                    return
                                    
                                elif "error" in chunk:
                                    error_msg = f"Ollama错误: {chunk['error']}"
                                    logger.error(error_msg)
                                    yield error_msg, None
                                    return
                                    
                            except json.JSONDecodeError as e:
                                logger.debug(f"JSON解析错误: {e}")
                                continue

        except httpx.TimeoutException:
            logger.error("Ollama工具调用请求超时")
            yield "请求超时，请检查Ollama服务状态", None
        except httpx.ConnectError:
            logger.error("无法连接到Ollama服务")
            yield "无法连接到Ollama服务，请确保服务正在运行", None
        except Exception as e:
            error_msg = f"Ollama函数调用错误: {str(e)}"
            logger.error(error_msg)
            yield error_msg, None


def create_instance(class_name, *args, **kwargs):
    """创建LLM实例的工厂函数"""
    # 处理YAML配置格式
    if isinstance(args[0], dict):
        config = args[0]
        # 如果配置中直接指定了类名，使用指定的类名
        if class_name in ["OpenAILLM", "OllamaLLM"]:
            return globals()[class_name](config)
        # 否则从配置中获取类名
        elif "selected_module" in config and "LLM" in config["selected_module"]:
            llm_class = config["selected_module"]["LLM"]
            if llm_class in globals():
                return globals()[llm_class](config.get("LLM", {}).get(llm_class, {}))
            else:
                raise ValueError(f"不支持的LLM类: {llm_class}")
        else:
            raise ValueError("配置中未指定LLM类")
    
    # 获取类对象
    cls = globals().get(class_name)
    if cls:
        # 创建并返回实例
        return cls(*args, **kwargs)
    else:
        raise ValueError(f"Class {class_name} not found")
