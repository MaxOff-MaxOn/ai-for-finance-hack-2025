import logging
import os
import re
import csv
import pandas as pd
import numpy as np
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

from src.clients import EmbeddingClient, EmbeddingModel, AnswerModel, TextGenClient
from src.vector_search_preprocessing import (
    save_chunks_with_embeddings,
    create_chunks,
    generate_embeddings,
)
from src.vector_search import (
    load_embeddings,
    find_similar_chunks,
    format_context,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

BASE_URL = "https://ai-for-finance-hack.up.railway.app/"


def prepare_data(embedding_client):
    """Prepare chunks with embeddings from train_data.csv."""
    logger.info("Loading training data")
    df = pd.read_csv("./train_data.csv")
    logger.info(f"Loaded {len(df)} documents")

    logger.info("Creating chunks")
    chunks_df = create_chunks(df)

    logger.info("Generating embeddings")
    checkpoint_file = "./chunks_with_embeddings_temp.csv"
    chunks_df = generate_embeddings(
        chunks_df,
        embedding_client,
        checkpoint_file=checkpoint_file,
        checkpoint_interval=100,
    )

    output_file = "./chunks_with_embeddings.csv"
    save_chunks_with_embeddings(chunks_df, output_file)
    logger.info(f"Saved chunks with embeddings to {output_file}")

    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
        logger.info(f"Removed temporary checkpoint file: {checkpoint_file}")

    return chunks_df


def answer_generation_with_rag(
    question, embedding_client, text_gen_client, chunks_df
):
    """
    Generate answer using RAG pipeline.

    Args:
        question: User question
        embedding_client: Client for generating embeddings
        text_gen_client: Client for generating answers
        chunks_df: DataFrame with chunks and embeddings

    Returns:
        Generated answer
    """
    question_embedding = embedding_client.get_embedding(question)
    question_embedding = np.array(question_embedding)

    similar_chunks = find_similar_chunks(
        question_embedding, chunks_df, top_k=5
    )

    top_indices = [idx for idx, _ in similar_chunks]
    context = format_context(chunks_df, top_indices)

    answer = text_gen_client.answer_generation(
        question=question, context=context
    )

    return answer


if __name__ == "__main__":
    EMBEDDER_API_KEY = os.getenv("EMBEDDER_API_KEY")
    LLM_API_KEY = os.getenv("LLM_API_KEY")

    if not EMBEDDER_API_KEY:
        logger.error("EMBEDDER_API_KEY not found in environment")
        raise ValueError("EMBEDDER_API_KEY must be set")

    if not LLM_API_KEY:
        logger.error("LLM_API_KEY not found in environment")
        raise ValueError("LLM_API_KEY must be set")

    base_embedding_client = OpenAI(
        base_url=BASE_URL,
        api_key=EMBEDDER_API_KEY,
        max_retries=3,
    )

    base_answer_client = OpenAI(
        base_url=BASE_URL,
        api_key=LLM_API_KEY,
        max_retries=3,
    )

    embedding_client = EmbeddingClient(
        base_embedding_client, EmbeddingModel.SMALL
    )
    text_gen_client = TextGenClient(base_answer_client, AnswerModel.MISTAL)

    chunks_file = "./chunks_with_embeddings.csv"
    if os.path.exists(chunks_file):
        logger.info(f"Loading existing chunks from {chunks_file}")
        chunks_df = load_embeddings(chunks_file)
        logger.info(f"Loaded {len(chunks_df)} chunks")
    else:
        logger.info("Chunks file not found, preparing data...")
        chunks_df = prepare_data(embedding_client)

    logger.info("Loading questions")
    questions = pd.read_csv("./questions.csv")
    questions_list = questions["Вопрос"].tolist()
    logger.info(f"Processing {len(questions_list)} questions")

    logger.info("Generating answers")
    answer_list = []
    for current_question in tqdm(
        questions_list, desc="Генерация ответов"
    ):
        try:
            answer = answer_generation_with_rag(
                current_question,
                embedding_client,
                text_gen_client,
                chunks_df,
            )
            answer_list.append(answer)
        except Exception as e:
            logger.error(f"Error processing question: {e}")
            answer_list.append("")

    def clean_answer(text):
        """Remove markdown formatting and clean text."""
        if not text:
            return ""
        text = str(text)
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^*]+)\*', r'\1', text)
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        text = text.replace("\n", " ").replace("\r", " ")
        text = " ".join(text.split())
        text = re.sub(r'«([^»]+)»', r'\1', text)
        text = re.sub(r'"([^"]+)"', r'\1', text)
        return text.strip()

    cleaned_answers = [clean_answer(answer) for answer in answer_list]

    questions["Ответы на вопрос"] = cleaned_answers
    questions.to_csv(
        "submission.csv",
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL,
    )
    logger.info("Saved results to submission.csv")
    logger.info("Process completed successfully")
