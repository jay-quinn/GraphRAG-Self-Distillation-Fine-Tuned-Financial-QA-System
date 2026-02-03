"""Azure Document Intelligence 连接验证脚本"""
import os
from dotenv import load_dotenv

load_dotenv()

def verify_azure_connection():
    """验证 Azure Document Intelligence 连接"""
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.core.credentials import AzureKeyCredential

    endpoint = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
    key = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY")

    if not endpoint or not key:
        print("错误: 缺少 Azure 配置")
        print(f"  ENDPOINT: {'已配置' if endpoint else '未配置'}")
        print(f"  KEY: {'已配置' if key else '未配置'}")
        return False

    try:
        client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(key)
        )
        print("Azure Document Intelligence 连接成功")
        print(f"  Endpoint: {endpoint}")
        return True
    except Exception as e:
        print(f"Azure 连接失败: {e}")
        return False

if __name__ == "__main__":
    verify_azure_connection()
