import enum
from openai import OpenAI

import requests

BASE_URL = "https://ai-for-finance-hack.up.railway.app/"


class AnswerModel(enum.StrEnum):
    # MISTRAL = "openrouter/mistralai/mistral-small-3.2-24b-instruct"
    # LLAMA = "openrouter/meta-llama/llama-3-70b-instruct"
    GROK = "x-ai/grok-3-mini"
    # GEMMA = "openrouter/google/gemma-3-27b-it"


class EmbeddingModel(enum.StrEnum):
    SMALL = "text-embedding-3-small"
    ADA = "text-embedding-ada-002"


class TextGenClient:
    def __init__(self, client: OpenAI, model: AnswerModel):
        self.client = client
        self._model = model

    def answer_generation(self, question, context=None):
        if context:
            prompt = (
                "Ты финансовый консультант. "
                "Ответь на вопрос пользователя, используя ТОЛЬКО информацию "
                "из предоставленного контекста.\n\n"
                f"Контекст из базы знаний:\n{context}\n\n"
                f"Вопрос: {question}\n\n"
                "Инструкции:\n"
                "- Используй только факты из контекста\n"
                "- Отвечай простым текстом без форматирования "
                "(без звездочек, заголовков, markdown)\n"
                "- Не используй ссылки на статьи или другие материалы\n"
                "- Если в контексте нет информации, скажи кратко "
                '"В предоставленном контексте нет информации '
                'по этому вопросу"\n'
                "- Отвечай четко и по делу, избегай лишних слов\n"
                "- Указывай конкретные цифры, сроки и названия "
                "из контекста\n"
                "- Если есть несколько пунктов, используй простую "
                "нумерацию: 1. 2. 3. без форматирования"
            )
        else:
            prompt = f"Ответь на вопрос: {question}"

        response = self.client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                }
            ],
        )
        return response.choices[0].message.content


class EmbeddingClient:
    def __init__(self, client: OpenAI, model: EmbeddingModel):
        self.client = client
        self._model = model

    def get_embedding(self, text):
        response = self.client.embeddings.create(model=self._model, input=text)
        return response.data[0].embedding


class RerankClient:
    URL = BASE_URL + "rerank"

    def __init__(self, api_key: str):
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

    def rerank_docs(self, query, documents):
        payload = {
            "model": "deepinfra/Qwen/Qwen3-Reranker-4B",
            "query": query,
            "documents": documents,
        }
        response = requests.post(self.URL, headers=self.headers, json=payload)
        return response.json()
