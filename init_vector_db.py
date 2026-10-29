"""
Spatial-RAG 第二步：读取 POI CSV，对 reviews 做 Embedding，写入本地 ChromaDB。

选择嵌入后端（任选其一）：
  - HuggingFace（默认，离线推理，首次运行需下载模型）：
      set EMBEDDING_PROVIDER=hf
      模型：sentence-transformers/all-MiniLM-L6-v2
  - OpenAI（需 API Key 与网络）：
      set EMBEDDING_PROVIDER=openai
      模型：text-embedding-3-small

也可命令行：python init_vector_db.py --provider hf
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import chromadb
import pandas as pd
from dotenv import load_dotenv

# 项目根目录与路径常量
ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "pois_shinjuku.csv"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "spatial_rag_pois"

HF_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_EMBED_MODEL = "text-embedding-3-small"


def load_poi_table(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(f"未找到 CSV，请先运行 generate_mock_data.py：{csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8")
    required = {"id", "name", "lat", "lon", "reviews"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少列: {missing}")
    return df


def embed_texts_hf(texts: list[str]) -> list[list[float]]:
    """使用本地 Sentence-Transformers 编码（384 维）。"""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(HF_MODEL_NAME)
    vectors = model.encode(
        texts,
        show_progress_bar=len(texts) > 10,
        convert_to_numpy=True,
    )
    return vectors.tolist()


def embed_texts_openai(texts: list[str]) -> list[list[float]]:
    """使用 OpenAI text-embedding-3-small（1536 维）。"""
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("使用 openai 后端时请设置环境变量 OPENAI_API_KEY（或写入 .env）")

    client = OpenAI(api_key=api_key)
    # 单次请求即可覆盖 MVP 数据量；若增大可在此分批
    resp = client.embeddings.create(model=OPENAI_EMBED_MODEL, input=texts)
    # API 保证与 input 顺序一致
    return [item.embedding for item in resp.data]


def build_chroma(
    df: pd.DataFrame,
    embeddings: list[list[float]],
    reset: bool,
) -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Shinjuku mock POIs; document = reviews"},
    )

    ids = [str(int(i)) for i in df["id"].tolist()]
    documents = df["reviews"].astype(str).tolist()
    metadatas = [
        {
            "poi_id": int(r["id"]),
            "name": str(r["name"]),
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
        }
        for _, r in df.iterrows()
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    count = collection.count()
    print(f"Chroma 集合「{COLLECTION_NAME}」已写入 {count} 条，持久化目录：{CHROMA_DIR}")


def main() -> None:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(description="初始化 Chroma 向量库（POI reviews）")
    parser.add_argument(
        "--provider",
        choices=["hf", "openai"],
        default=os.getenv("EMBEDDING_PROVIDER", "hf").lower(),
        help="hf=本地 MiniLM；openai=text-embedding-3-small（需 OPENAI_API_KEY）",
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="若已存在同名 collection，默认会删除后重建；加此参数则仍用 get_or_create（可能重复 id 报错）",
    )
    args = parser.parse_args()
    reset = not args.no_reset

    df = load_poi_table(CSV_PATH)
    texts = df["reviews"].astype(str).tolist()

    if args.provider == "hf":
        print(f"Embedding 后端: HuggingFace / {HF_MODEL_NAME}")
        embeddings = embed_texts_hf(texts)
    else:
        print(f"Embedding 后端: OpenAI / {OPENAI_EMBED_MODEL}")
        embeddings = embed_texts_openai(texts)

    build_chroma(df, embeddings, reset=reset)


if __name__ == "__main__":
    main()
