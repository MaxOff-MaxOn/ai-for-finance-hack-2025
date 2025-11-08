import logging
import os
import ast
import pandas as pd
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def create_chunks(df, chunk_size=800, chunk_overlap=200):
    """Create semantic chunks from markdown texts."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks_data = []
    logger.info(
        f"Processing {len(df)} documents with chunk_size={chunk_size}, overlap={chunk_overlap}"
    )

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Chunking documents"):
        original_id = row["id"]
        annotation = row["annotation"]
        tags = row["tags"]
        text = str(row["text"]) if pd.notna(row["text"]) else ""

        if not text.strip():
            logger.warning(f"Empty text for document {original_id}, skipping")
            continue

        text_chunks = text_splitter.split_text(text)

        for chunk_idx, chunk_text in enumerate(text_chunks):
            chunk_id = f"{original_id}_chunk_{chunk_idx}"
            chunks_data.append(
                {
                    "chunk_id": chunk_id,
                    "original_id": original_id,
                    "annotation": annotation,
                    "tags": tags,
                    "text": chunk_text,
                    "chunk_index": chunk_idx,
                    "chunk_count": len(text_chunks),
                }
            )

    chunks_df = pd.DataFrame(chunks_data)
    logger.info(f"Created {len(chunks_df)} chunks from {len(df)} documents")
    return chunks_df


def generate_embeddings(chunks_df, embedding_client, checkpoint_file=None, checkpoint_interval=100):
    """Generate embeddings for all chunks with checkpointing."""
    logger.info(f"Generating embeddings for {len(chunks_df)} chunks")
    embeddings = []

    start_idx = 0
    if checkpoint_file and os.path.exists(checkpoint_file):
        try:
            checkpoint_df = pd.read_csv(checkpoint_file)
            if len(checkpoint_df) > 0:
                embeddings = checkpoint_df["embedding"].apply(
                    lambda x: ast.literal_eval(x) if isinstance(x, str) else x
                ).tolist()
                start_idx = len(embeddings)
                logger.info(
                    f"Resumed from checkpoint: {start_idx} embeddings already generated"
                )
        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}. Starting from scratch.")

    processed_count = 0
    for idx, row in tqdm(
        chunks_df.iterrows(),
        total=len(chunks_df),
        desc="Generating embeddings",
        initial=start_idx,
    ):
        if processed_count < start_idx:
            processed_count += 1
            continue

        text = str(row["text"])
        try:
            embedding = embedding_client.get_embedding(text)
            embeddings.append(embedding)
        except Exception as e:
            logger.error(
                f"Failed to generate embedding for chunk {row['chunk_id']}: {e}"
            )
            embeddings.append(None)

        processed_count += 1

        if checkpoint_file and processed_count % checkpoint_interval == 0:
            temp_df = chunks_df.iloc[:len(embeddings)].copy()
            temp_df["embedding"] = embeddings
            temp_df["embedding"] = temp_df["embedding"].apply(
                lambda x: np.array(x).tolist() if x is not None else None
            )
            temp_df.to_csv(checkpoint_file, index=False, encoding="utf-8")
            logger.info(
                f"Checkpoint saved: {len(embeddings)}/{len(chunks_df)} embeddings"
            )

    chunks_df["embedding"] = embeddings
    successful_embeddings = sum(1 for e in embeddings if e is not None)
    logger.info(
        f"Successfully generated {successful_embeddings}/{len(embeddings)} embeddings"
    )
    return chunks_df


def save_chunks_with_embeddings(chunks_df, output_file):
    """Save chunks with embeddings to CSV."""
    logger.info(f"Saving chunks with embeddings to {output_file}")
    chunks_df_export = chunks_df.copy()
    chunks_df_export["embedding"] = chunks_df_export["embedding"].apply(
        lambda x: np.array(x).tolist() if x is not None else None
    )
    chunks_df_export.to_csv(output_file, index=False, encoding="utf-8")
    logger.info(f"Saved {len(chunks_df_export)} chunks to {output_file}")
