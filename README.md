# AI for Finance Hack 2025

RAG-пайплайн для ответов на финансовые вопросы по базе знаний (CSV).

**Автор:** [Maxim Dautov](https://github.com/MaxOff-MaxOn) (`MaxOff-MaxOn`)

Хакатон: AI for Finance Hack 2025.

## Что внутри

- чанкинг документов и генерация эмбеддингов;
- векторный поиск (cosine / FAISS в финальном сабмите);
- генерация ответов LLM с контекстом из базы знаний;
- отдельный финальный скрипт сабмита с кэшем и ретраями.

Подробнее: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Быстрый старт

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# заполните EMBEDDER_API_KEY и LLM_API_KEY

python main.py
```

Финальный сабмит:

```bash
cd clever_script_for_submit
python main.py
```

## Переменные окружения

| Переменная | Описание |
|---|---|
| `EMBEDDER_API_KEY` | API-ключ эмбеддера |
| `LLM_API_KEY` | API-ключ LLM |
| `EMBEDDER_BASE_URL` | опционально, URL эмбеддера |
| `LLM_BASE_URL` | опционально, URL LLM |

Шаблон — `.env.example`. Секреты в git не коммитятся.

## Структура

```
├── main.py                         # базовый RAG-запуск
├── src/                            # клиенты API, чанкинг, векторный поиск
├── baseline/                       # baseline без RAG
├── clever_script_for_submit/       # финальный пайплайн сабмита
├── docs/ARCHITECTURE.md            # описание архитектуры
├── train_data.csv                  # база знаний
├── questions.csv                   # вопросы
├── best_submission.csv             # лучший результат
├── requirements.txt
└── .env.example
```

## Как работает

1. Документы из `train_data.csv` режутся на чанки и получают эмбеддинги.
2. Для каждого вопроса ищутся релевантные чанки.
3. LLM отвечает, опираясь на найденный контекст.
4. Результат сохраняется в `submission.csv` (`ID вопроса`, `Вопрос`, `Ответы на вопрос`).

## Качество и итерации

- `baseline/` — ответ без retrieval, нижняя граница качества.
- `main.py` + `src/` — прозрачный RAG для отладки.
- `clever_script_for_submit/` — боевой пайплайн: FAISS, более плотный чанкинг, устойчивые ретраи, кэш эмбеддингов.
- `best_submission.csv` — зафиксированный лучший прогон.

## Требования

- Python 3.11+
- файлы `train_data.csv` (`id`, `annotation`, `tags`, `text`) и `questions.csv` (колонка `Вопрос`)

## Автор

Разработано **Maxim Dautov** для портфолио / хакатона AI for Finance Hack 2025.  
GitHub: [MaxOff-MaxOn](https://github.com/MaxOff-MaxOn)
