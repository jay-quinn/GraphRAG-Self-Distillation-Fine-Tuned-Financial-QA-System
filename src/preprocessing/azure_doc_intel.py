"""Azure Document Intelligence 调用封装模块"""
import os
import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, DocumentContentFormat
from azure.core.credentials import AzureKeyCredential
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ConversionResult:
    """文档转换结果"""
    success: bool
    markdown: Optional[str] = None
    page_count: int = 0
    error: Optional[str] = None
    conversion_time: float = 0.0


class AzureDocIntelClient:
    """Azure Document Intelligence 客户端封装"""

    def __init__(self):
        endpoint = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
        key = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY")

        if not endpoint or not key:
            raise ValueError("缺少 Azure Document Intelligence 配置")

        self.client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(key)
        )
        self.model_id = "prebuilt-layout"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type(Exception),
        reraise=True
    )
    def convert_pdf_to_markdown(self, pdf_path: str) -> ConversionResult:
        """将 PDF 文件转换为 Markdown 格式"""
        start_time = time.time()

        try:
            pdf_path = Path(pdf_path)
            if not pdf_path.exists():
                return ConversionResult(
                    success=False,
                    error=f"文件不存在: {pdf_path}"
                )

            with open(pdf_path, "rb") as f:
                pdf_bytes = f.read()

            poller = self.client.begin_analyze_document(
                self.model_id,
                body=pdf_bytes,
                output_content_format=DocumentContentFormat.MARKDOWN,
                content_type="application/pdf"
            )

            result = poller.result()
            conversion_time = time.time() - start_time

            return ConversionResult(
                success=True,
                markdown=result.content,
                page_count=len(result.pages) if result.pages else 0,
                conversion_time=conversion_time
            )

        except Exception as e:
            return ConversionResult(
                success=False,
                error=str(e),
                conversion_time=time.time() - start_time
            )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type(Exception),
        reraise=True
    )
    def convert_url_to_markdown(self, url: str) -> ConversionResult:
        """将 URL 指向的文档转换为 Markdown 格式"""
        start_time = time.time()

        try:
            poller = self.client.begin_analyze_document(
                self.model_id,
                AnalyzeDocumentRequest(url_source=url),
                output_content_format=DocumentContentFormat.MARKDOWN
            )

            result = poller.result()
            conversion_time = time.time() - start_time

            return ConversionResult(
                success=True,
                markdown=result.content,
                page_count=len(result.pages) if result.pages else 0,
                conversion_time=conversion_time
            )

        except Exception as e:
            return ConversionResult(
                success=False,
                error=str(e),
                conversion_time=time.time() - start_time
            )
