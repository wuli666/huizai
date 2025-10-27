#!/usr/bin/env python3
"""
Robot API Server Launcher
启动智能语音助手 API 服务器
"""

import uvicorn
import sys
import os
from pathlib import Path

# 添加当前目录到Python路径
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def main():
    """启动Robot API服务器"""
    print("🤖 启动智能语音助手服务器...")
    print("📍 服务地址: http://localhost:8001")
    print("📍 WebSocket地址: ws://localhost:8001/ws/{client_id}")
    print("📍 聊天页面: http://localhost:8001/robot_chat")
    print("📍 配置文件: config/config.yaml")
    print()
    
    try:
        # 启动服务器
        uvicorn.run(
            "src.robot_api_server:app",
            host="0.0.0.0",
            port=8001,
            reload=False,  # 在生产环境中设置为False
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n👋 服务器已停止")
    except Exception as e:
        print(f"❌ 服务器启动失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 