import pandas as pd
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def create_chunks(df, chunk_size=800, chunk_overlap=200):
    """
    Create semantic chunks from markdown texts using recursive character splitting.

    Args:
        df: DataFrame with columns: id, annotation, tags, text
        chunk_size: Maximum size of each chunk in characters
        chunk_overlap: Overlap between chunks in characters

    Returns:
        DataFrame with chunks containing: chunk_id, original_id, annotation, tags, text, chunk_index
    """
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

        # Split text into chunks
        text_chunks = text_splitter.split_text(text)

        # Create chunk records with metadata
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
    logger.info(f"Average chunks per document: {len(chunks_df) / len(df):.2f}")

    return chunks_df


if __name__ == "__main__":
    logger.info("Starting text chunking process")

    input_file = "../train_data.csv"
    output_file = "./chunks.csv"

    logger.info(f"Loading data from {input_file}")
    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} documents")

    chunks_df = create_chunks(df)

    logger.info(f"Saving chunks to {output_file}")
    chunks_df.to_csv(output_file, index=False, encoding="utf-8")

    logger.info("Chunking process completed successfully")
