"""Gemini API 连接验证脚本"""
import os
from dotenv import load_dotenv

load_dotenv()

def verify_gemini_connection():
    """验证 Gemini API 连接"""
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    if not api_key:
        print("错误: 缺少 GEMINI_API_KEY")
        return False

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents="Say 'Hello' in one word."
        )
        print("Gemini API 连接成功")
        print(f"  Model: {model_name}")
        print(f"  Response: {response.text.strip()}")
        return True
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg or "Resource exhausted" in error_msg:
            print("Gemini API 配置正确 (当前配额已用尽)")
            print(f"  Model: {model_name}")
            return True
        print(f"Gemini 连接失败: {e}")
        return False

if __name__ == "__main__":
    verify_gemini_connection()
