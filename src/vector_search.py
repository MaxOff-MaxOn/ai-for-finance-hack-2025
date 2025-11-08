import pandas as pd
import numpy as np
from typing import List, Tuple
import ast


def load_embeddings(file_path: str) -> pd.DataFrame:
    """Load chunks with embeddings from CSV file."""
    df = pd.read_csv(file_path)
    df["embedding"] = df["embedding"].apply(
        lambda x: np.array(ast.literal_eval(x)) if isinstance(x, str) else x
    )
    return df


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def find_similar_chunks(
    query_embedding: np.ndarray,
    chunks_df: pd.DataFrame,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """Find top-k most similar chunks to query embedding."""
    similarities = []

    for idx, row in chunks_df.iterrows():
        chunk_embedding = row["embedding"]
        if chunk_embedding is not None:
            try:
                chunk_array = np.array(chunk_embedding)
                if chunk_array.size > 0:
                    similarity = cosine_similarity(query_embedding, chunk_array)
                    similarities.append((idx, similarity))
            except (TypeError, ValueError):
                continue

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]


def format_context(chunks_df: pd.DataFrame, indices: List[int]) -> str:
    """Format selected chunks as context string."""
    context_parts = []
    for idx in indices:
        row = chunks_df.iloc[idx]
        text = row["text"]
        annotation = row.get("annotation", "")
        if annotation:
            context_parts.append(f"[{annotation}]\n{text}")
        else:
            context_parts.append(text)
    return "\n\n---\n\n".join(context_parts)

