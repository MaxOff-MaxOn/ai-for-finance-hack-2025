# Архитектура — AI for Finance Hack 2025

**Автор:** Maxim Dautov ([MaxOff-MaxOn](https://github.com/MaxOff-MaxOn))

## Обзор

Система строит ответы на финансовые вопросы по корпусу документов: retrieval по эмбеддингам + генерация LLM с найденным контекстом (RAG).

```
questions.csv ──┐
                ├──► embedding ──► top-k chunks ──► LLM ──► submission.csv
train_data.csv ─┘         ▲
                          │
                   chunks + embeddings
```

## Компоненты

### `src/`

| Модуль | Роль |
|---|---|
| `clients.py` | HTTP-клиенты эмбеддера, LLM и (при необходимости) реранкера |
| `vector_search_preprocessing.py` | чанкинг текстов, батч-эмбеддинги, сохранение артефактов |
| `vector_search.py` | поиск похожих чанков (cosine similarity) |
| `retrieval_engine.py` | оркестрация retrieval-шагов |
| `chunk_data.py` | утилиты разбиения документов |

### `main.py`

Базовый end-to-end пайплайн:

1. подготовка `chunks_with_embeddings.csv` (если ещё нет);
2. чтение `questions.csv`;
3. для каждого вопроса — retrieval top-k и генерация ответа;
4. запись `submission.csv`.

### `clever_script_for_submit/`

Финальный сабмит хакатона: более плотный чанкинг, FAISS-индекс, промпт-инженерия, кэш промежуточных артефактов, устойчивость к ретраям API.

### `baseline/`

Контрольный запуск без полноценного RAG — точка сравнения качества.

## Данные

| Файл | Назначение |
|---|---|
| `train_data.csv` | база знаний (`id`, `annotation`, `tags`, `text`) |
| `questions.csv` | вопросы для инференса |
| `best_submission.csv` | лучший сохранённый результат |

Секреты только через `.env` (`EMBEDDER_API_KEY`, `LLM_API_KEY`).

## Решения и компромиссы

- **Чанкинг с overlap** — чтобы не терять границы разделов финансовых регламентов.
- **Top-k контекст** — баланс между полнотой и лимитом токенов LLM.
- **Отдельный финальный скрипт** — быстрые эксперименты в `main.py` / `src/`, стабильный сабмит в `clever_script_for_submit/`.
