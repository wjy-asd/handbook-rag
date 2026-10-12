# -*- coding: utf-8 -*-
"""
Agent 交互启动入口
"""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.agent_graph import run_agent

if __name__ == "__main__":
    print("===== 广州华商学院学生制度智能Agent =====")
    print("输入问题，exit退出\n")
    history = []
    while True:
        user_input = input("👤 用户：")
        if user_input.strip().lower() == "exit":
            print("🤖 结束对话")
            break
        ans, _ = run_agent(user_input, history)
        print(f"🤖 Agent：{ans}\n")
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": ans})
