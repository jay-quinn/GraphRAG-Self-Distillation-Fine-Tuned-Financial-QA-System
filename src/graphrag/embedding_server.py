"""OpenAI 兼容的 BGE-M3 嵌入服务。

使用 FastAPI 提供 /v1/embeddings 端点，兼容 OpenAI API 格式。
"""
import argparse
import os
from typing import Optional, Union

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI(title="BGE-M3 Embedding Service")

model: SentenceTransformer = None
model_name: str = "bge-m3"


class EmbeddingRequest(BaseModel):
    input: Union[str, list[str]]
    model: str = "bge-m3"
    encoding_format: Optional[str] = "float"
    dimensions: Optional[int] = None


class EmbeddingData(BaseModel):
    object: str = "embedding"
    embedding: list[float]
    index: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingData]
    model: str
    usage: dict


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "local"


class ModelsResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


@app.get("/v1/models")
async def list_models() -> ModelsResponse:
    return ModelsResponse(data=[ModelInfo(id=model_name)])


@app.post("/v1/embeddings")
async def create_embeddings(request: EmbeddingRequest) -> EmbeddingResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    texts = request.input if isinstance(request.input, list) else [request.input]

    try:
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        embeddings = embeddings.tolist() if hasattr(embeddings, "tolist") else list(embeddings)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    data = [EmbeddingData(embedding=emb, index=i) for i, emb in enumerate(embeddings)]
    total_tokens = sum(len(t.split()) for t in texts)

    return EmbeddingResponse(
        data=data,
        model=model_name,
        usage={"prompt_tokens": total_tokens, "total_tokens": total_tokens},
    )


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}


def main():
    global model, model_name

    parser = argparse.ArgumentParser(description="BGE-M3 嵌入服务")
    parser.add_argument("--model-path", type=str, default="/home/models/bge-m3", help="模型路径")
    parser.add_argument("--model-name", type=str, default="bge-m3", help="模型名称")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="服务地址")
    parser.add_argument("--port", type=int, default=8001, help="服务端口")
    parser.add_argument("--device", type=str, default=None, help="设备 (cuda:0, cpu 等)")
    args = parser.parse_args()

    model_name = args.model_name
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"加载模型: {args.model_path}")
    print(f"设备: {device}")

    model = SentenceTransformer(args.model_path, device=device, trust_remote_code=True)
    print(f"模型加载完成，维度: {model.get_sentence_embedding_dimension()}")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
