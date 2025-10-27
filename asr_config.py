#!/usr/bin/env python3
"""
Sherpa-ONNX ASR配置文件
"""

import os
from pathlib import Path

# ASR模型配置
class ASRConfig:
    def __init__(self):
        # 模型文件路径配置 - SenseVoice模型
        self.model_dir = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"  # SenseVoice模型目录
        
        # SenseVoice模型文件（注意：SenseVoice使用不同的文件结构）
        self.model_path = os.path.join(self.model_dir, "model.onnx")  # SenseVoice主模型文件
        
        # 词汇表文件
        self.tokens_path = os.path.join(self.model_dir, "tokens.txt")
        
        # SenseVoice特定配置
        self.use_sense_voice = True  # 标记使用SenseVoice模型
        
        # 识别参数
        self.decoding_method = "greedy_search"
        self.max_active_paths = 4
        self.enable_endpoint_detection = True
        self.rule1_min_trailing_silence = 2.4
        self.rule2_min_trailing_silence = 1.2
        self.rule3_min_utterance_length = 300
        
        # 音频参数
        self.sample_rate = 16000
        self.chunk_size = 1600  # 0.1秒的音频块
    
    def check_model_files(self):
        """检查模型文件是否存在"""
        missing_files = []
        
        files_to_check = [
            self.model_path,
            self.tokens_path
        ]
        
        for file_path in files_to_check:
            if not os.path.exists(file_path):
                missing_files.append(file_path)
        
        return missing_files
    
    def print_config(self):
        """打印配置信息"""
        print("=== Sherpa-ONNX ASR配置 ===")
        print(f"模型目录: {self.model_dir}")
        print(f"模型文件: {self.model_path}")
        print(f"Tokens: {self.tokens_path}")
        print(f"采样率: {self.sample_rate}Hz")
        print(f"解码方法: {self.decoding_method}")
        
        # 检查文件
        missing = self.check_model_files()
        if missing:
            print("\n❌ 缺少以下模型文件:")
            for file in missing:
                print(f"  - {file}")
        else:
            print("\n✅ 所有模型文件都存在")

# 创建全局配置实例
asr_config = ASRConfig()

if __name__ == "__main__":
    asr_config.print_config() 