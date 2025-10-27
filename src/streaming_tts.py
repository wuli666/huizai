import re
import logging
import time
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class StreamingTTSProcessor:
    """🚀 优化的两段式流式TTS处理器
    
    策略：
    1. 第一段：快速响应 - 检测到第一个完整句子OR超时后立即生成TTS
    2. 第二段：完整回复 - LLM完成后，剩余内容作为一个整体生成TTS
    
    优化点：
    - 添加超时机制，避免等待过久
    - 更平滑的优先级处理
    - 智能长度检测
    """
    
    def __init__(self, robot_instance):
        self.robot = robot_instance
        self.buffer = ""
        self.first_segment_sent = False  # 🚀 标记是否已发送第一段
        self.start_time = None  # ⏰ 开始接收内容的时间
        
        # 🔍 第一段检测模式：强结束符 + 弱结束符
        self.strong_patterns = [r'[。！？]']  # 强结束符，优先使用
        self.weak_patterns = [r'[，；]']      # 弱结束符，长句子时使用
        
        # 📏 分段参数 - 优化后更灵活
        self.min_first_segment = 4   # 第一段最小长度（降低）
        self.max_first_segment = 30  # 第一段最大长度（提高）
        self.timeout_threshold = 2.0  # 超时阈值：2秒后强制生成第一段
        self.long_sentence_threshold = 20  # 长句子阈值：超过这个长度考虑弱分段符
        
    def add_content(self, content):
        """添加新内容并处理优化的两段式分段"""
        if not content:
            return
        
        # ⏰ 记录开始时间
        if self.start_time is None:
            self.start_time = time.time()
            
        self.buffer += content
        
        # 🚀 如果还没发送第一段，尝试智能检测
        if not self.first_segment_sent:
            first_segment = self._extract_first_segment_smart()
            if first_segment:
                self.first_segment_sent = True
                logger.info(f"🚀 [第一段TTS] '{first_segment}'")
                # 🔄 使用普通优先级，避免强制中断造成卡顿
                self.robot._queue_tts_request(first_segment, priority="normal")
                return
        
        # 🔄 第一段已发送，后续内容都暂存等待flush
        logger.debug(f"📦 [暂存内容] 当前缓冲区长度: {len(self.buffer)}字符")
    
    def _extract_first_segment_smart(self):
        """🧠 智能提取第一段：结合长度、时间、标点符号"""
        current_time = time.time()
        elapsed_time = current_time - self.start_time if self.start_time else 0
        
        # 🚫 太短的内容不分段
        if len(self.buffer) < self.min_first_segment:
            return None
        
        # ⏰ 超时机制：如果等待超过阈值且有足够内容，强制生成第一段
        if (elapsed_time > self.timeout_threshold and 
            len(self.buffer) >= self.min_first_segment):
            
            # 尝试在合适位置截断
            segment = self._find_good_breakpoint()
            if segment:
                logger.info(f"⏰ [超时第一段] 等待{elapsed_time:.1f}秒后触发")
                return segment
        
        # 🔍 优先寻找强结束符
        for pattern in self.strong_patterns:
            match = re.search(pattern, self.buffer)
            if match:
                end_pos = match.end()
                segment = self.buffer[:end_pos].strip()
                
                # ✅ 检查长度是否合适
                if (len(segment) >= self.min_first_segment and 
                    len(segment) <= self.max_first_segment):
                    
                    # 🔄 从缓冲区中移除已处理的部分
                    self.buffer = self.buffer[end_pos:].strip()
                    return segment
        
        # 🔍 长句子时，考虑弱结束符
        if len(self.buffer) >= self.long_sentence_threshold:
            for pattern in self.weak_patterns:
                match = re.search(pattern, self.buffer)
                if match:
                    end_pos = match.end()
                    segment = self.buffer[:end_pos].strip()
                    
                    # ✅ 检查长度是否合适（弱分段符要求更高）
                    if (len(segment) >= self.min_first_segment + 2 and 
                        len(segment) <= self.max_first_segment):
                        
                        # 🔄 从缓冲区中移除已处理的部分
                        self.buffer = self.buffer[end_pos:].strip()
                        logger.info(f"🔗 [弱分段符] 长句子分段")
                        return segment
        
        # 🚫 没找到合适的分段点
        return None
    
    def _find_good_breakpoint(self):
        """🔍 寻找合适的强制分段点（超时时使用）"""
        # 限制在合理长度内
        max_len = min(len(self.buffer), self.max_first_segment)
        text_to_check = self.buffer[:max_len]
        
        # 🔍 尝试在空格处分段
        space_pos = text_to_check.rfind(' ', self.min_first_segment, max_len)
        if space_pos > 0:
            segment = self.buffer[:space_pos].strip()
            self.buffer = self.buffer[space_pos:].strip()
            return segment
        
        # 🔍 尝试在逗号等位置分段
        for pattern in self.weak_patterns:
            matches = list(re.finditer(pattern, text_to_check))
            if matches:
                # 取最后一个匹配
                match = matches[-1]
                end_pos = match.end()
                segment = self.buffer[:end_pos].strip()
                self.buffer = self.buffer[end_pos:].strip()
                return segment
        
        # 🔄 最后手段：强制分段
        if len(text_to_check) >= self.min_first_segment:
            segment = text_to_check.strip()
            self.buffer = self.buffer[len(segment):].strip()
            return segment
        
        return None
    
    def flush(self):
        """🔚 处理缓冲区中剩余的内容（第二段）"""
        if not self.buffer.strip():
            logger.debug("🔚 flush: 缓冲区为空，无需处理")
            return
        
        # 🧹 清理文本
        cleaned_text = self._clean_text_for_tts(self.buffer.strip())
        
        if cleaned_text:
            # 📦 智能处理长文本：如果太长，考虑分成更小的块
            if len(cleaned_text) > 100:
                logger.info(f"📦 [第二段TTS] 长文本({len(cleaned_text)}字符)，考虑分块处理")
                chunks = self._split_long_text(cleaned_text)
                for i, chunk in enumerate(chunks):
                    logger.debug(f"📦 [第二段块{i+1}] '{chunk[:30]}{'...' if len(chunk) > 30 else ''}'")
                    self.robot._queue_tts_request(chunk, priority="normal")
            else:
                logger.info(f"📦 [第二段TTS] 长度: {len(cleaned_text)}字符")
                logger.debug(f"📦 [第二段内容] '{cleaned_text[:50]}{'...' if len(cleaned_text) > 50 else ''}'")
                self.robot._queue_tts_request(cleaned_text, priority="normal")
        
        # 🔄 清空缓冲区，为下次对话准备
        self.clear_buffer()
    
    def _split_long_text(self, text, max_chunk_size=80):
        """📦 智能分割长文本，避免单个TTS请求过长"""
        if len(text) <= max_chunk_size:
            return [text]
        
        chunks = []
        remaining = text
        
        while len(remaining) > max_chunk_size:
            # 寻找合适的分割点
            chunk_end = max_chunk_size
            
            # 优先在句号处分割
            for pattern in [r'[。！？]', r'[，；]']:
                matches = list(re.finditer(pattern, remaining[:max_chunk_size]))
                if matches:
                    chunk_end = matches[-1].end()
                    break
            
            # 如果没找到标点，在空格处分割
            if chunk_end == max_chunk_size:
                space_pos = remaining.rfind(' ', max_chunk_size//2, max_chunk_size)
                if space_pos > 0:
                    chunk_end = space_pos
            
            chunk = remaining[:chunk_end].strip()
            if chunk:
                chunks.append(chunk)
            
            remaining = remaining[chunk_end:].strip()
        
        # 添加剩余部分
        if remaining.strip():
            chunks.append(remaining.strip())
        
        return chunks
    
    def _clean_text_for_tts(self, text):
        """🔧 清理和验证TTS文本"""
        if not text:
            return ""
        
        # 移除首尾空白
        cleaned = text.strip()
        
        # 🚫 跳过过短的文本
        if len(cleaned) <= 2:
            return ""
        
        # 🚫 跳过纯标点符号的片段
        punctuation_chars = '，。！？；：、（）【】""''《》·…—,.!?;:()[]"\'<>-'
        punctuation_only = all(c in punctuation_chars for c in cleaned)
        if punctuation_only:
            logger.debug(f"🚫 跳过纯标点符号片段: '{cleaned}'")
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
        if len(actual_content.strip()) < 3:
            logger.debug(f"🚫 跳过实际内容不足的片段: '{cleaned}'")
            return ""
        
        return cleaned
    
    def clear_buffer(self):
        """🔄 清空缓冲区，重置状态"""
        self.buffer = ""
        self.first_segment_sent = False
        self.start_time = None
        logger.debug("🔄 StreamingTTSProcessor 状态已重置")