# 测试文档

## 关于辉仔
辉仔是由辉途智能开发的AI语音助手，具有以下特点：

1. **语音交互**：支持实时语音对话
2. **工具调用**：可以调用多种工具完成复杂任务
3. **智能RAG**：具备文档检索增强生成能力
4. **Live2D显示**：支持Live2D虚拟形象显示

## API接口说明
辉仔支持以下主要API接口：

- `chat()`: 主要对话接口
- `_should_use_rag()`: RAG意图识别
- `_retrieve_relevant_docs()`: 文档检索
- `_build_enhanced_query()`: 查询增强

## 配置信息
系统主要配置包括：
- ASR模块：FunASR
- TTS模块：EdgeTTS  
- LLM模块：OpenAILLM (deepseek-chat)
- VAD模块：SileroVAD

## 技术特点
- 支持前端音频模式
- 智能工具调用系统
- 多模块可配置架构
- WebSocket实时通信 