"""Gemini API 调用封装，包含重试和速率限制处理"""
import os
import time
import random
from typing import Optional, Dict, Any
from dataclasses import dataclass

from google import genai
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)
from dotenv import load_dotenv

load_dotenv()


@dataclass
class GeminiResponse:
    """Gemini 响应结果"""
    success: bool
    text: Optional[str] = None
    error: Optional[str] = None
    retry_count: int = 0


class GeminiClient:
    """Gemini API 客户端封装"""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

        if not self.api_key:
            raise ValueError("缺少 GEMINI_API_KEY")

        self.client = genai.Client(api_key=self.api_key)
        self._last_call_time = 0
        self._min_interval = 0.1

    def _wait_for_rate_limit(self):
        """等待以遵守速率限制"""
        elapsed = time.time() - self._last_call_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call_time = time.time()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        retry=retry_if_exception_type(Exception),
        reraise=True
    )
    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> GeminiResponse:
        """生成文本响应"""
        self._wait_for_rate_limit()

        try:
            config = genai.types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens
            )

            if system_instruction:
                config.system_instruction = system_instruction

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config
            )

            return GeminiResponse(
                success=True,
                text=response.text
            )

        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "Resource exhausted" in error_msg:
                jitter = random.uniform(0.9, 1.1)
                time.sleep(2 * jitter)
                raise
            return GeminiResponse(
                success=False,
                error=error_msg
            )

    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None
    ) -> GeminiResponse:
        """生成 JSON 格式响应"""
        json_prompt = f"{prompt}\n\n请以 JSON 格式返回结果。"
        return self.generate(
            prompt=json_prompt,
            system_instruction=system_instruction,
            temperature=0.3
        )
