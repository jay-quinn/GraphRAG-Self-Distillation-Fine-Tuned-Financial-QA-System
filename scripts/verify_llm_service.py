#!/usr/bin/env python3
"""验证本地 LLM 服务可用性。"""
from __future__ import annotations

import argparse
import sys

from openai import OpenAI


def main():
    parser = argparse.ArgumentParser(description="验证本地 LLM 服务")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen2.5-7B-Instruct")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="dummy")

    # 测试模型列表
    print("检查可用模型...")
    try:
        models = client.models.list()
        print(f"可用模型: {[m.id for m in models.data]}")
    except Exception as e:
        print(f"获取模型列表失败: {e}")
        return 1

    # 测试推理
    print("\n测试推理...")
    try:
        response = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": "1+1等于多少？"}],
            temperature=0.0,
            max_tokens=32,
        )
        answer = response.choices[0].message.content
        print(f"问题: 1+1等于多少？")
        print(f"回答: {answer}")
        print("\nLLM 服务验证通过!")
        return 0
    except Exception as e:
        print(f"推理失败: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
