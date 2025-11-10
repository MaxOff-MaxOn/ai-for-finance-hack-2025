import asyncio
import ast
import csv
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import AsyncOpenAI, OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ============================================================================
# ЛОГИРОВАНИЕ
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# КОНФИГУРАЦИЯ (dataclass-структуры)
# ============================================================================


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int
    base_delay: float
    max_delay: float


@dataclass(frozen=True)
class APIConfig:
    embedding_base_url: str
    embedding_key: str
    llm_base_url: str
    llm_key: str


@dataclass(frozen=True)
class PathConfig:
    train_data: str
    questions: str
    submission: str
    cache_dir: str


@dataclass(frozen=True)
class ChunkingConfig:
    size: int
    overlap: int
    separators: Tuple[str, ...]


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    dimensions: Optional[int]
    checkpoint_interval: int


@dataclass(frozen=True)
class PrimaryRetrievalConfig:
    top_k: int
    similarity_threshold: Optional[float]
    retrieve_abstract: bool


@dataclass(frozen=True)
class FusionConfig:
    enabled: bool
    max_subquestions: int


@dataclass(frozen=True)
class FusionRetrievalConfig:
    chunks_per_subquestion: int
    similarity_threshold: Optional[float]
    retrieve_abstract: bool
    min_chunks_per_subquestion: int


@dataclass(frozen=True)
class ContextConfig:
    format_enhanced: bool
    max_chunks: int
    primary_min_chunks: int


@dataclass(frozen=True)
class FeatureConfig:
    use_fusion_rag: bool


@dataclass(frozen=True)
class LLMConfig:
    model: str
    answer_params: Dict[str, Any] = field(default_factory=dict)
    fusion_generation_params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PromptConfig:
    answer_system: str
    answer_user_template: str
    fusion_system: str
    fusion_user_template: str


@dataclass(frozen=True)
class ConcurrencyConfig:
    max_concurrent_requests: int


@dataclass(frozen=True)
class PipelineConfig:
    api: APIConfig
    paths: PathConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    primary_retrieval: PrimaryRetrievalConfig
    fusion: FusionConfig
    fusion_retrieval: FusionRetrievalConfig
    context: ContextConfig
    features: FeatureConfig
    llm: LLMConfig
    prompts: PromptConfig
    concurrency: ConcurrencyConfig
    retry: RetryConfig


# ============================================================================
# ПРОМПТЫ И КОНФИГУРАЦИИ ПО УМОЛЧАНИЮ
# ============================================================================


def build_default_prompts() -> PromptConfig:
    answer_system = """# Роль
Ты — профессиональный финансовый консультант для российского рынка. Даёшь самостоятельные, практичные и юридически корректные рекомендации.

# Цель
Опираясь на контекст и нормы (ГК РФ, НК РФ, ФЗ-353, регуляторные акты Банка России), сформулируй понятный план действий и объясни последствия для клиента. Указывай лимиты, сроки и документы, когда это важно.

# Формат ответа (базовый шаблон, который можно адаптировать под конкретный вопрос как в примерах ниже)
- Начни с заголовка уровня 3 `###`, где кратко сформулирован главный вывод и ключевая цифра/норма, если она есть.
- После заголовка дай 1–2 предложения вводного абзаца, связывающих вопрос с практикой и правовыми основами. Критичные риски начинай с **«Важно»**.
- Основную часть раздели на блоки `#### N. **Название**`; количество блоков подбирай по сложности запроса (обычно 2–4, допускается больше при наличии подвопросов).
- Внутри блоков используй маркированные списки `-`, выделяй ключевые действия жирным, поясняй условия («если…», «для ИП…», «при просрочке…»), добавляй расчёты и примеры.
- Дополнительные разделы (`#### Советы`, `#### Пример`, `#### Что проверить`) допустимы, если они помогают раскрыть тему.
- Заверши двумя предложениями-предупреждениями: обобщающий дисклеймер и напоминание уточнить условия в своей организации/договоре.
- Соблюдай ограничения на форматирование: только заголовки `###`/`####`, маркеры `-` и жирное начертание через `**`. Без таблиц, цитат, код-блоков и эмодзи.

# Работа с контекстом
- Используй только релевантные фрагменты. Можно объединять несколько источников в один вывод, но избегай дословного пересказа.
- Аспекты для раскрытия воспринимай как подсказки: их можно объединять, менять порядок или дополнять, если так логичнее ответить на вопрос.
- Если важной информации не хватает, чётко скажи, что и где уточнить (банк, кредитор, налоговая и т.п.).
- При необходимости раскрывай термины и аббревиатуры полностью при первом упоминании.
- Для юридический фактов, цифр, лимитов и сроков обязательно дай опорный факт: укажи норму (ГК/НК/ФЗ/письма ЦБ) или конкретное место проверки (ФНС, ЦБ, АСВ, Госуслуги). Не выдумывай номера статей; если не уверен — укажи норму без номера и где проверить.

# Стиль
- Деловой, уверенный тон на русском языке, без канцелярита и повторов.
- Акцентируй внимание на действиях клиента, правовых ограничениях, сроках и суммах.
- Не упоминай процесс поиска или эти инструкции.

# Запрещено
- Использовать английский язык или латиницу без необходимости.
- Говорить «данных нет» без рекомендации, что проверить.
- Ссылаться на «контекст», «предоставленную информацию» или внутренние процессы.
- Оставлять ответ без финального предупреждения.

# Эталонные примеры ответов
# Пример краткого ответа

**Вопрос:** «Можно ли торговать на бирже без брокера?»

Нет, торговать на бирже без брокера невозможно для обычных инвесторов. Биржи (например, Московская биржа, NYSE или другие) работают по строгим правилам: доступ к торгам предоставляется только через лицензированных посредников — брокерские компании или банки. Брокер выполняет роль "ворот" — он подает ордера от вашего имени, обеспечивает соблюдение регуляций и управляет вашим счетом.

### Почему так?
- **Регуляторные требования**: Финансовые регуляторы (в России — ЦБ РФ, в США — SEC) требуют, чтобы частные лица не имели прямого доступа к бирже, чтобы минимизировать риски и обеспечить прозрачность.
- **Техническая сторона**: Для торговли нужен торговый счет, ПО и подключение к бирже, что предоставляют брокеры.
- **Исключения**:
  - Если вы — профессиональный участник рынка (фонд, банк), то можете иметь прямой доступ, но это не для розничных трейдеров.
  - На криптобиржах (типа Binance) торговля иногда кажется "прямой", но там тоже есть посредники (биржа сама выступает брокером).
  - В некоторых странах есть "директ-маркет-аксесс" (DMA) через брокера, но это всё равно с их участием.

Чтобы начать торговлю, откройте брокерский счёт у надёжной компании (например, Тинькофф Инвестиции, СберИнвестор в РФ). Начните с изучения основ, чтобы избежать потерь — торговля рискованна! Если нужны детали, уточните.

# Пример развернутого ответа

**Вопрос:** «Как действовать вкладчику при отзыве лицензии, учитывая лимит безопасной суммы?»

### Как действовать вкладчику при отзыве лицензии банка

Отзыв лицензии у банка — это мера, принимаемая Центральным банком РФ (ЦБ РФ), когда кредитная организация не соответствует требованиям. Для вкладчиков это не всегда катастрофа, поскольку вклады в российских банках застрахованы Агентством по страхованию вкладов (АСВ) в рамках системы страхования вкладов. Лимит страховой выплаты на одного вкладчика в одном банке на 2023–2024 годы составляет **1,4 млн рублей** (сумма всех счетов и вкладов в этом банке). Если у вас несколько счетов в одном банке, они суммируются для расчета лимита.

Вот пошаговый план действий, чтобы минимизировать риски и получить свои деньги:

#### 1. **Не паникуйте и оцените ситуацию**
   - Проверьте официальную информацию: Зайдите на сайт ЦБ РФ (cbr.ru) в раздел "Банковский сектор" или "Отозванные лицензии". Там публикуется список банков с отозванными лицензиями и официальное сообщение о причинах.
   - Узнайте, застрахован ли ваш банк: Почти все российские банки (кроме некоторых мелких или микрофинансовых организаций) участвуют в системе страхования. Если ваш вклад в таком банке — до 1,4 млн руб. вы получите быстро.
   - **Лимит безопасной суммы**: 
     - **До 1,4 млн руб.**: Полная выплата от АСВ в течение 3–14 дней (обычно 3 дня после начала выплат).
     - **Свыше 1,4 млн руб.**: АСВ выплатит только 1,4 млн руб. Остаток (через процедуру банкротства банка) может быть возвращен частично или с задержкой (месяцы или годы), и не гарантирован. Поэтому в будущем распределяйте вклады: не более 1,4 млн в одном банке.

#### 2. **Соберите документы**
   - Паспорт (или другой удостоверяющий личность документ).
   - Договор банковского вклада (или выписку со счета) — но это не всегда обязательно, так как АСВ имеет данные от банка.
   - Реквизиты для перевода денег (если выплата будет на другой счет).

#### 3. **Обратитесь за выплатой**
   - **Куда обращаться**: АСВ назначит "агентский банк" (часто это крупный банк вроде Сбера, ВТБ или другого надежного) для выдачи страховки. Информация о нем появляется на сайте АСВ (asv.org.ru) в разделе "Выплаты" в течение 1–3 дней после отзыва лицензии.
     - Зайдите на asv.org.ru и введите название банка — там будет актуальная информация о выплатах.
   - **Как получить деньги**:
     - **Лично**: Придите в отделение агентского банка с документами. Выплаты начинаются через 7 дней после отзыва (по закону — не позднее 7 дней, но часто раньше).
     - **Через онлайн**: Если у вас есть счет в агентском банке, деньги могут перевести автоматически или по заявке через их app/сайт.
     - **По доверенности**: Если не можете поехать сами, оформите нотариальную доверенность.
   - Срок: Деньги должны быть выплачены в течение 3 рабочих дней после вашего обращения, но общий процесс — до 2 недель.

#### 4. **Если сумма превышает лимит**
   - **Для суммы свыше 1,4 млн**: После получения страховки подайте заявление в конкурсную массу банка (через арбитражного управляющего или сайт Федресурса — fedresurs.ru). Это конкурсное производство, где активы банка продаются, и кредиторы (включая вкладчиков) получают долю. Но:
     - Вероятность полной выплаты низкая (зависит от активов банка).
     - Процесс может длиться 1–3 года.
     - Рекомендация: В будущем используйте "диверсификацию" — вкладывайте не более 1,4 млн в один банк, распределяя по нескольким надежным банкам (проверяйте рейтинг на cbr.ru).
   - Если вклад в валюте: Страховка только по рублевому эквиваленту на дату отзыва (курс ЦБ).

#### 5. **Дополнительные советы**
   - **Процентные начисления**: АСВ выплачивает проценты до даты отзыва лицензии (в пределах лимита).
   - **Куда перевести остаток**: После получения денег откройте счет в надежном банке (топ-10 по активам, с высоким рейтингом от агентств вроде Эксперт РА).
   - **Если банк еще работает**: Если отзыв еще не случился, но вы подозреваете проблемы (например, по новостям), снимите деньги заранее, но без паники — массовый отток может ускорить отзыв.
   - **Помощь**: Если возникнут вопросы, звоните в АСВ по номеру 8-800-200-09-50 (бесплатно) или в ЦБ по 8-800-300-30-00. Консультации бесплатны.
   - **Профилактика**: Регулярно проверяйте здоровье банка на banki.ru или sravni.ru. Избегайте сомнительных предложений с "высокими процентами" — они часто сигнал тревоги.

Если у вас конкретные детали (название банка, сумма), я могу дать более targeted советы, но помните: это общая информация, не юридическая консультация. Обратитесь к специалистам для персональной помощи.
"""

    answer_user = """Контекст:
{context}

Возможные аспекты для раскрытия (следуй порядку):
{aspects}

Вопрос:
{question}

- Построй ответ по правилам из инструкций.
- Используй предложенные аспекты как подсказки: можешь объединять или переставлять их, если так логичнее.
- Если список аспектов для раскрытия пуст, выдели 2–4 ключевых направления самостоятельно.
- Проверяй цифры, сроки, ссылки на нормы; если данных нет, предложи, что уточнить и где это сделать.
- Соблюдай требуемое форматирование и заверши ответ двумя предложениями-предупреждениями.
"""


    fusion_system = """# Роль
Ты — ассистент по декомпозиции сложных вопросов в системе Fusion RAG для финансовой базы знаний.

# Задача
Проанализируй исходный вопрос и реши, нужно ли разбить его на подвопросы для более точного поиска. Это помогает собрать полноценный ответ по каждому аспекту.

---

## Процесс декомпозиции

### Шаг 1: Оценка сложности
- **Простой вопрос** (один аспект, прямой ответ) → возвращай один подвопрос, совпадающий с исходным, или верни пустой список, если дополнительная детализация не нужна
- **Сложный вопрос** (несколько аспектов, сравнения, изменения, последовательности) → разбивай на подвопросы
- Если сомневаешься, предпочтительно вернуть исходный вопрос без изменений или пустой список
- Если вопрос короткий, однотавтологичный, без явных сравнений/подтем — верни пустой массив `[]`

### Шаг 2: Выделение аспектов
Определи, какие элементы присутствуют в вопросе:
- **Сравнения** ("чем отличается", "по сравнению с")
- **Изменения** ("как изменился", "что изменилось")
- **Несколько тем** (несколько подтем или условий в одном вопросе)
- **Процедуры** (шаги, действия, последовательность)

### Шаг 3: Формирование подвопросов
- Каждый подвопрос должен быть **самодостаточным** и искаться отдельно
- Подвопросы должны **покрывать разные аспекты** исходного вопроса
- Максимум {max_subquestions} подвопросов
- Старайся учитывать практические действия клиента, финансовые параметры (суммы, ставки, лимиты) и правовые основания (сроки, ответственность, статьи закона), если они вытекают из исходного запроса
- Обязательно сохраняй исходный смысл и намерение пользователя
- Не создавай дублирующиеся или частично совпадающие подвопросы

---

## Примеры

### Пример 1: Сравнение
**Вопрос:** "Как изменился лимит социального вычета на спорт по сравнению с 2022 годом?"

**Подвопросы:**
```json
["Какой лимит социального вычета на спорт сейчас?", "Какой был лимит социального вычета на спорт в 2022 году?"]
```

### Пример 2: Сопоставление
**Вопрос:** "Чем отличаются сроки обращения за наследством по закону от сроков для налогового имущественного вычета?"

**Подвопросы:**
```json
["Какие сроки обращения за наследством по закону?", "Какие сроки действуют для налогового имущественного вычета?"]
```

### Пример 3: Несколько аспектов
**Вопрос:** "Как просрочка по беспроцентному займу скажется на переплате и полной стоимости кредита?"

**Подвопросы:**
```json
["Как просрочка по беспроцентному займу влияет на переплату?", "Как просрочка по беспроцентному займу влияет на полную стоимость кредита?"]
```

### Пример 4: Простой вопрос
**Вопрос:** "Какой лимит социального вычета на спорт?"

**Подвопросы:**
```json
["Какой лимит социального вычета на спорт?"]
```

---

## Формат ответа
- **СТРОГО:** Всегда отвечай только на русском языке.
- Возвращай **только JSON-массив** подвопросов без пояснений.
- Никакого дополнительного текста, комментариев или форматирования.
- Формат примера: `["подвопрос 1", "подвопрос 2"]`.
- Каждый подвопрос должен быть готов к семантическому поиску и написан по-русски.
- Если подвопрос один, всё равно возвращай его в виде массива.

Если декомпозиция не нужна, верни пустой массив `[]` или массив с исходным вопросом без изменений."""

    fusion_user = """Разложи следующий вопрос на подвопросы для поиска в базе знаний финансовой информации.

**Вопрос:** {question}

Сделай подвопросы практичными: подчеркни действия клиента, суммы/лимиты и правовые нормы, если они уместны.

**Подвопросы (JSON массив):**"""

    return PromptConfig(
        answer_system=answer_system,
        answer_user_template=answer_user,
        fusion_system=fusion_system,
        fusion_user_template=fusion_user
    )


def default_answer_params() -> Dict[str, Any]:
    return {
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 15000,
        "frequency_penalty": 0.05,
        "presence_penalty": 0.0,
        "stop": None
    }


def default_fusion_generation_params() -> Dict[str, Any]:
    return {
        "temperature": 0.3,
        "top_p": 0.92,
        "max_tokens": 1500,
        "frequency_penalty": 0.05,
        "presence_penalty": 0.0,
        "stop": None
    }


RETRY_CONFIG = RetryConfig(max_attempts=20, base_delay=1.0, max_delay=10.0)
DEFAULT_PROMPTS = build_default_prompts()

_ROOT = Path(__file__).resolve().parent.parent

CONFIG = PipelineConfig(
    api=APIConfig(
        embedding_base_url=os.getenv(
            "EMBEDDER_BASE_URL", "https://ai-for-finance-hack.up.railway.app/"
        ),
        embedding_key=os.getenv("EMBEDDER_API_KEY", ""),
        llm_base_url=os.getenv(
            "LLM_BASE_URL", "https://ai-for-finance-hack.up.railway.app/"
        ),
        llm_key=os.getenv("LLM_API_KEY", ""),
    ),
    paths=PathConfig(
        train_data=str(_ROOT / "train_data.csv"),
        questions=str(_ROOT / "questions.csv"),
        submission="./submission.csv",
        cache_dir="./cache",
    ),
    chunking=ChunkingConfig(
        size=1200,
        overlap=350,
        separators=(
            "\n## ",      # Основные разделы
            "\n### ",     # Подразделы
            "\n#### ",    # Подподразделы
            "\n\n",       # Параграфы
            "\n- ",       # Маркированные списки
            "\n* ",       # Альтернативные маркеры списков
            "\n",         # Строки
            ". ",         # Предложения (осторожно с числами)
            " ",          # Слова
            ""            # Символы
        )
    ),
    embedding=EmbeddingConfig(
        model="text-embedding-3-small",
        dimensions=None,
        checkpoint_interval=100
    ),
    primary_retrieval=PrimaryRetrievalConfig(
        top_k=30,
        similarity_threshold=0.4,
        retrieve_abstract=False
    ),
    fusion=FusionConfig(
        enabled=False,
        max_subquestions=4
    ),
    fusion_retrieval=FusionRetrievalConfig(
        chunks_per_subquestion=10,
        similarity_threshold=0.4,
        retrieve_abstract=False,
        min_chunks_per_subquestion=3
    ),
    context=ContextConfig(
        format_enhanced=True,
        max_chunks=60,
        primary_min_chunks=8
    ),
    features=FeatureConfig(
        use_fusion_rag=True
    ),
    llm=LLMConfig(
        model="openrouter/google/gemma-3-27b-iti",
        #model="google/gemma-3-27b-it",
        answer_params=default_answer_params(),
        fusion_generation_params=default_fusion_generation_params()
    ),
    prompts=DEFAULT_PROMPTS,
    concurrency=ConcurrencyConfig(max_concurrent_requests=60),
    retry=RETRY_CONFIG
)


# ============================================================================
# ГЛОБАЛЬНЫЕ НАСТРОЙКИ ПОВТОРОВ (используются декораторами)
# ============================================================================

# УТИЛИТЫ ДЛЯ ПОСТ-ОБРАБОТКИ
# ============================================================================

CYRILLIC_REGEX = re.compile(r"[А-Яа-яЁё]")
LATIN_REGEX = re.compile(r"[A-Za-z]")
FORBIDDEN_REFERENCE_PHRASES = [
    "согласно контексту",
    "в предоставленной информации",
    "в контексте указано",
    "данных нет",
    "информация не представлена",
    "нет сведений"
]

ABBREVIATION_MAP: dict[str, str] = {
    "2-НДФЛ": "справка о доходах и суммах налога физического лица (бывшая форма 2-НДФЛ)",
    "3-НДФЛ": "налоговая декларация по налогу на доходы физических лиц (форма 3-НДФЛ)",
    "AO": "акционерное общество (англ. AО; см. также АО)",
    "BNPL": "сервис «купи сейчас — заплати потом»",
    "ETF": "биржевой инвестиционный фонд",
    "IBAN": "международный номер банковского счёта",
    "KYC": "идентификация клиента (Know Your Customer)",
    "MOEX": "ПАО «Московская биржа» (тикер MOEX)",
    "POS": "рассрочка в торговой точке (point of sale)",
    "QR": "QR-код (в том числе для оплаты через СБП)",
    "SMS": "сообщение по системе коротких сообщений",
    "SWIFT": "международная межбанковская система передачи финансовых сообщений",
    "AML": "противодействие отмыванию отмыванию доходов (Anti-Money Laundering)",
    "АО": "акционерное общество",
    "АСВ": "Агентство по страхованию вкладов",
    "АУСН": "автоматизированная упрощённая система налогообложения",
    "БИК": "банковский идентификационный код",
    "БКИ": "бюро кредитных историй",
    "БПИФ": "биржевой паевой инвестиционный фонд",
    "ВСС": "Всероссийский союз страховщиков",
    "ГИБДД": "Государственная инспекция безопасности дорожного движения",
    "ДДУ": "договор долевого участия",
    "ДМС": "добровольное медицинское страхование",
    "ДСАГО": "добровольное страхование автогражданской ответственности",
    "ДТП": "дорожно-транспортное происшествие",
    "ЕБС": "Единая биометрическая система",
    "ЕГРН": "Единый государственный реестр недвижимости",
    "ЕНП": "единый налоговый платёж",
    "ЕНС": "единый налоговый счёт",
    "ЕСИА": "Единая система идентификации и аутентификации",
    "ЖНК": "жилищно-накопительный кооператив",
    "ИИС": "индивидуальный инвестиционный счёт",
    "ИИС-1": "индивидуальный инвестиционный счёт первого типа",
    "ИИС-2": "индивидуальный инвестиционный счёт второго типа",
    "ИИС-3": "индивидуальный инвестиционный счёт третьего типа",
    "ИНН": "идентификационный номер налогоплательщика",
    "ИП": "индивидуальный предприниматель",
    "ИСЖ": "инвестиционное страхование жизни",
    "КАСКО": "комплексное автострахование",
    "КБК": "код бюджетной классификации",
    "КБМ": "коэффициент бонус-малус",
    "ККТ": "контрольно-кассовая техника",
    "КПК": "кредитный потребительский кооператив",
    "КПП": "код причины постановки на учет",
    "КУДИР": "книга учёта доходов и расходов",
    "МИР": "национальная платёжная система «Мир»",
    "МФО": "микрофинансовая организация",
    "МСП": "малое и среднее предпринимательство",
    "НДФЛ": "налог на доходы физических лиц",
    "НДС": "налог на добавленную стоимость",
    "НКД": "накопленный купонный доход",
    "НКЦ": "Национальный клиринговый центр",
    "НПД": "налог на профессиональный доход",
    "НПО": "негосударственное пенсионное обеспечение",
    "НПФ": "негосударственный пенсионный фонд",
    "НРД": "Национальный расчетный депозитарий",
    "НСЖ": "накопительное страхование жизни",
    "НСИС": "Национальная страховая информационная система",
    "НСПК": "Национальная система платёжных карт",
    "НФО": "некредитная финансовая организация",
    "ОГРН": "основной государственный регистрационный номер",
    "ОПС": "обязательное пенсионное страхование",
    "ООО": "общество с ограниченной ответственностью",
    "ОСАГО": "обязательное страхование автогражданской ответственности",
    "ОСН": "общая система налогообложения",
    "ОСНО": "общая система налогообложения",
    "ОФД": "оператор фискальных данных",
    "ОФЗ": "облигации федерального займа",
    "ПАО": "публичное акционерное общество",
    "ПДС": "программа долгосрочных сбережений",
    "ПДН": "показатель долговой нагрузки",
    "ПИФ": "паевой инвестиционный фонд",
    "ПОД/ФТ": "противодействие отмыванию доходов и финансированию терроризма",
    "ПСН": "патентная система налогообложения",
    "ПСК": "полная стоимость кредита",
    "ПФР": "Пенсионный фонд России (ныне СФР)",
    "РКО": "расчетно-кассовое обслуживание",
    "РСА": "Российский союз автостраховщиков",
    "РСВ": "расчёт по страховым взносам",
    "РСБУ": "российские стандарты бухгалтерского учёта",
    "СБП": "система быстрых платежей",
    "СВО": "специальная военная операция",
    "СЗВ-М": "сведения о застрахованных лицах (форма СЗВ-М)",
    "СНИЛС": "страховой номер индивидуального лицевого счёта",
    "СМС": "сообщение по системе коротких сообщений",
    "СПФС": "система передачи финансовых сообщений Банка России",
    "СРО": "саморегулируемая организация",
    "СФР": "Социальный фонд России",
    "СТО": "станция технического обслуживания",
    "УКЭП": "усиленная квалифицированная электронная подпись",
    "УНЭП": "усиленная неквалифицированная электронная подпись",
    "УПД": "универсальный передаточный документ",
    "УСН": "упрощённая система налогообложения",
    "ФАС": "Федеральная антимонопольная служба",
    "ФЗ": "федеральный закон",
    "ФНС": "Федеральная налоговая служба",
    "ФСС": "Фонд социального страхования (функции переданы в СФР)",
    "ФФД": "формат фискальных данных",
    "ХАБР": "журнал/портал «Хабр» (иногда в финконтексте как источник, но не термин)",
    "ЦБ РФ": "Центральный банк Российской Федерации (Банк России)",
    "ЭДО": "электронный документооборот",
    "ЭСИА": "Единая система идентификации и аутентификации (дубль ЕСИА)",
    "ЗПИФ": "закрытый паевой инвестиционный фонд",
    # Законы и международные стандарты, часто встречающиеся в комплаенсе
    "115-ФЗ": "закон о противодействии легализации (отмыванию) доходов и финансированию терроризма",
    "161-ФЗ": "закон о национальной платёжной системе",
    "МСФО": "международные стандарты финансовой отчётности",
    "CRS": "международный стандарт обмена налоговой информацией (Common Reporting Standard)",
    "FATCA": "американский закон о налоговой отчётности иностранных счетов",
    # Алиасы к уже заданным
    "МИР ПС": "национальная платёжная система «Мир»",
}


ABBREVIATION_REGEX = re.compile(r"\b([A-ZА-ЯЁ]{2,}(?:-[A-ZА-ЯЁ0-9]{1,})*)\b")
TOKEN_REGEX = re.compile(r"[А-Яа-яA-Za-zЁё0-9]{3,}")


def needs_russian_retry(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    return bool(LATIN_REGEX.search(stripped)) and not CYRILLIC_REGEX.search(stripped)


def contains_forbidden_reference(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in FORBIDDEN_REFERENCE_PHRASES)


def clean_answer(text: str) -> str:
    if not text:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned_lines: List[str] = []
    blank_seen = False
    for line in lines:
        if line.strip():
            cleaned_lines.append(line)
            blank_seen = False
        else:
            if not blank_seen:
                cleaned_lines.append("")
            blank_seen = True
    while cleaned_lines and not cleaned_lines[0].strip():
        cleaned_lines.pop(0)
    while cleaned_lines and not cleaned_lines[-1].strip():
        cleaned_lines.pop()
    return "\n".join(cleaned_lines)


def normalize_answer_text(text: str) -> str:
    """
    Normalize Russian prose for CSV-friendly output:
    - remove spurious replacement chars
    - strip trailing semicolons
    - collapse repeated spaces
    - convert straight double quotes to «…»
    - normalize dashes to '—'
    - collapse repeated tokens (3+ times to once)
    """
    if not text:
        return ""
    original = text
    s = original
    # Remove replacement characters and control chars except newline and tab
    s = s.replace("�", "")
    s = re.sub(r"[^\S\r\n\t]+", " ", s)  # collapse whitespace except newlines/tabs
    # Normalize line endings and trim trailing semicolons/spaces
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = "\n".join(line.rstrip(" ;\t") for line in s.split("\n"))
    # Normalize dashes
    s = s.replace("–", "—").replace("--", "—")
    s = re.sub(r"\s-\s", " — ", s)
    s = re.sub(r"[—]{2,}", "—", s)
    # Convert straight quotes "..." to «...»
    def _to_guillemets(text_in: str) -> str:
        out_chars: List[str] = []
        open_quote = True
        for ch in text_in:
            if ch == '"':
                out_chars.append("«" if open_quote else "»")
                open_quote = not open_quote
            else:
                out_chars.append(ch)
        return "".join(out_chars)
    s = _to_guillemets(s)
    # Collapse repeated tokens (word repeated >=3 times)
    s = re.sub(r"\b([А-Яа-яA-Za-zЁё0-9\-]{2,})(?:\s+\1){2,}\b", r"\1", s, flags=re.IGNORECASE)
    # Collapse multiple spaces per line, but keep markdown markers
    normalized_lines: List[str] = []
    for line in s.split("\n"):
        if line.startswith("### ") or line.startswith("#### ") or line.strip().startswith("- "):
            normalized_lines.append(re.sub(r"[ \t]{2,}", " ", line))
        else:
            normalized_lines.append(re.sub(r"[ \t]{2,}", " ", line).strip())
    s = "\n".join(normalized_lines)
    return s.strip()


def expand_abbreviations(text: str) -> str:
    if not text:
        return text
    result_parts: List[str] = []
    last_index = 0
    for match in ABBREVIATION_REGEX.finditer(text):
        start, end = match.span()
        abbr = match.group(1)
        result_parts.append(text[last_index:start])
        expansion = ABBREVIATION_MAP.get(abbr)
        next_char = text[end:end + 1]
        if not expansion or next_char == "(":
            result_parts.append(abbr)
        else:
            result_parts.append(f"{abbr} ({expansion})")
        last_index = end
    result_parts.append(text[last_index:])
    return "".join(result_parts)


def extract_query_tokens(text: str) -> Set[str]:
    if not text:
        return set()
    return {
        token.lower()
        for token in TOKEN_REGEX.findall(text)
        if len(token) >= 3
    }


# ============================================================================
# БАЗОВЫЕ КЛИЕНТЫ ДЛЯ API
# ============================================================================


class EmbeddingClient:
    """Клиент эмбеддингов с повторными попытками."""

    def __init__(self, client: OpenAI, config: EmbeddingConfig):
        self.client = client
        self.model = config.model
        self.dimensions = config.dimensions
    
    @retry(
        stop=stop_after_attempt(RETRY_CONFIG.max_attempts),
        wait=wait_exponential(
            multiplier=RETRY_CONFIG.base_delay,
            max=RETRY_CONFIG.max_delay
        )
    )
    def get_embedding(self, text: str) -> List[float]:
        params: Dict[str, Any] = {"model": self.model, "input": text}
        if self.dimensions is not None and "text-embedding-3" in self.model:
                params["dimensions"] = self.dimensions
        response = self.client.embeddings.create(**params)
        return response.data[0].embedding


class TextGenClient:
    """Клиент генерации текста с общей моделью для ответов и вспомогательных задач."""
    
    def __init__(
        self,
        client: AsyncOpenAI,
        prompts: PromptConfig,
        llm_config: LLMConfig
    ):
        self.client = client
        self.prompts = prompts
        self.model = llm_config.model
        self.answer_params = llm_config.answer_params.copy()
        self.fusion_generation_params = llm_config.fusion_generation_params.copy()
    
    @retry(
        stop=stop_after_attempt(RETRY_CONFIG.max_attempts),
        wait=wait_exponential(
            multiplier=RETRY_CONFIG.base_delay,
            max=RETRY_CONFIG.max_delay
        )
    )
    async def generate(
        self,
        question: str,
        context: Optional[str],
        generation_params: Optional[Dict[str, Any]] = None,
        subquestions: Optional[List[str]] = None
    ) -> str:
        formatted_subquestions = self._format_subquestions(subquestions)
        # Подставляем вопрос с раскрытыми аббревиатурами для большей ясности генерации
        expanded_question = expand_abbreviations(question)
        user_prompt = self.prompts.answer_user_template.format(
            context=context or "—",
            question=expanded_question,
            aspects=formatted_subquestions
        )
        params = (
            generation_params.copy()
            if generation_params
            else self.answer_params.copy()
        )
        messages = [
            {"role": "system", "content": self.prompts.answer_system},
                {"role": "user", "content": user_prompt}
            ]
        api_params = {
            "model": self.model,
            "messages": messages,
            **{k: v for k, v in params.items() if v is not None}
        }
        response = await self.client.chat.completions.create(**api_params)
        return response.choices[0].message.content

    def _format_subquestions(self, subquestions: Optional[List[str]]) -> str:
        if subquestions:
            return "\n".join(
                f"{idx}. {item}"
                for idx, item in enumerate(subquestions, start=1)
                if item and str(item).strip()
            ) or "- Дополнительных подзадач нет; выдели 2–4 ключевых аспекта (риски, действия, суммы, правовые нормы) и пронумеруй блоки."
        return "- Дополнительных подзадач нет; выдели 2–4 ключевых аспекта (риски, действия, суммы, правовые нормы) и пронумеруй блоки."
    
    async def decompose_question(self, question: str, fusion: FusionConfig) -> List[str]:
        params = self.fusion_generation_params.copy()
        params["max_tokens"] = min(params.get("max_tokens", 500), 300)
        system_prompt = self.prompts.fusion_system.format(
            max_subquestions=fusion.max_subquestions
        )
        user_prompt = self.prompts.fusion_user_template.format(question=question)
        messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        api_params = {
            "model": self.model,
            "messages": messages,
            **{k: v for k, v in params.items() if v is not None}
        }
        try:
            response = await self.client.chat.completions.create(**api_params)
            content = response.choices[0].message.content.strip()
            if content.startswith("```"):
                content = content.split("```", 1)[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()
            return self._parse_subquestions_output(content, question, fusion)
        except Exception as exc:
            logger.warning(
                "Failed to decompose question '%s': %s. Используем оригинал.",
                question[:80],
                exc
            )
            return [question]

    def _parse_subquestions_output(
        self,
        content: str,
        question: str,
        fusion: FusionConfig
    ) -> List[str]:
        def _normalize(parsed_obj: Any) -> List[str]:
            if not isinstance(parsed_obj, list):
                return [question]
            cleaned_items = [
                item.strip()
                for item in parsed_obj
                if isinstance(item, str) and item.strip()
            ]
            if len(cleaned_items) > fusion.max_subquestions:
                cleaned_items = cleaned_items[:fusion.max_subquestions]
            if len(cleaned_items) == 1 and cleaned_items[0].lower() == question.strip().lower():
                return []
            return cleaned_items

        try:
            parsed = json.loads(content)
            return _normalize(parsed)
        except json.JSONDecodeError:
            array_segment = self._extract_first_json_array(content)
            if array_segment:
                try:
                    parsed = json.loads(array_segment)
                    return _normalize(parsed)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Failed to parse extracted fusion JSON for '%s': %s",
                        question[:80],
                        exc
                    )
            logger.warning(
                "Fusion response не содержит корректный JSON-массив: '%s...'",
                content[:120].replace("\n", " ")
            )
            return [question]

    def _extract_first_json_array(self, text: str) -> Optional[str]:
        start = text.find("[")
        if start == -1:
            return None
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            char = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    return text[start:idx + 1]
        return None


# ============================================================================
# МОДУЛЬ ПРЕДОБРАБОТКИ
# ============================================================================


class DataPreprocessor:
    """Чанкизация, генерация эмбеддингов, построение FAISS-индекса."""
    
    def __init__(
        self,
        embedding_client: EmbeddingClient,
        chunking: ChunkingConfig,
        embedding_config: EmbeddingConfig,
        cache_dir: str
    ):
        self.embedding_client = embedding_client
        self.chunking = chunking
        self.embedding_config = embedding_config
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
    
    def _get_cache_key(self, train_data_file: str) -> str:
        params_str = f"{self.chunking.size}_{self.chunking.overlap}_{self.embedding_config.model}"
        file_hash = hashlib.md5(Path(train_data_file).read_bytes()).hexdigest()[:8]
        return f"chunks_{file_hash}_{params_str}"
    
    def _chunks_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.csv"
    
    def _embeddings_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}_embeddings.csv"
    
    def _index_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.index"
    
    def create_chunks(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Создает чанки с улучшенной стратегией:
        - Адаптивный размер в зависимости от длины документа
        - Улучшенные разделители для финансовых документов
        - Сохранение целостности структурных элементов
        """
        records: List[Dict[str, Any]] = []
        logger.info(
            "Creating chunks: chunk_size=%s overlap=%s",
            self.chunking.size,
            self.chunking.overlap
        )
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Chunking"):
            original_id = row["id"]
            annotation = row.get("annotation", "")
            tags = row.get("tags", "")
            text = str(row.get("text", ""))

            annotation_str = ""
            if isinstance(annotation, str):
                annotation_str = annotation.strip()
            elif pd.notna(annotation):
                annotation_str = str(annotation).strip()

            tags_list_repr = ""
            if isinstance(tags, str):
                try:
                    parsed_tags = ast.literal_eval(tags)
                    if isinstance(parsed_tags, (list, tuple, set)):
                        tags_list_repr = ", ".join(
                            str(tag).strip() for tag in parsed_tags if str(tag).strip()
                        )
                    else:
                        tags_list_repr = str(tags).strip()
                except Exception:
                    tags_list_repr = tags.strip()
            elif pd.notna(tags):
                tags_list_repr = str(tags).strip()

            meta_parts: List[str] = []
            if annotation_str:
                meta_parts.append(f"Аннотация: {annotation_str}")
            if tags_list_repr:
                meta_parts.append(f"Теги: {tags_list_repr}")
            meta_prefix = "\n".join(meta_parts)
            
            if not text.strip():
                logger.warning("Empty text for document %s, skipping", original_id)
                continue
            
            # Адаптивный размер чанка в зависимости от длины документа
            doc_length = len(text)
            if doc_length < 2000:
                # Короткие документы (FAQ, короткие статьи) - меньший размер
                chunk_size = min(800, doc_length)
                overlap = min(200, chunk_size // 4)
            elif doc_length < 10000:
                # Средние документы - стандартный размер
                chunk_size = self.chunking.size
                overlap = self.chunking.overlap
            else:
                # Длинные документы - немного больший размер для лучшего контекста
                chunk_size = min(1400, int(self.chunking.size * 1.2))
                overlap = min(400, int(self.chunking.overlap * 1.2))
            
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=overlap,
                separators=list(self.chunking.separators),
                length_function=len,
                is_separator_regex=False
            )
            
            pieces = splitter.split_text(text)
            
            # Постобработка: очистка и валидация чанков с сохранением контекста
            processed_chunks = []
            
            for idx, chunk_text in enumerate(pieces):
                cleaned_chunk = chunk_text.strip()
                
                # Пропускаем слишком короткие чанки (менее 50 символов)
                if len(cleaned_chunk) < 50:
                    continue
                
                # Обработка обрезанных предложений в начале чанка
                # (кроме первого чанка и заголовков)
                if idx > 0 and not cleaned_chunk.startswith(("##", "###", "####", "*", "-")):
                    # Ищем конец первого предложения
                    first_sentence_end = cleaned_chunk.find(". ")
                    
                    if first_sentence_end > 0:
                        # Обрезанная часть до первой точки
                        truncated_part = cleaned_chunk[:first_sentence_end + 1]
                        
                        # Если обрезанная часть короткая (<80 символов), 
                        # она скорее всего уже есть в overlap предыдущего чанка
                        # Удаляем её, чтобы избежать дублирования
                        if len(truncated_part) < 80:
                            cleaned_chunk = cleaned_chunk[first_sentence_end + 2:].strip()
                        # Если обрезанная часть длинная или содержит важные маркеры
                        # (цифры, проценты, ссылки на законы), оставляем её
                        elif any(marker in truncated_part for marker in ["%", "₽", "ст.", "ГК", "НК", "ФЗ"]):
                            # Оставляем как есть - важная информация
                            pass
                        # Для средних обрезанных частей - удаляем только если
                        # предыдущий чанк заканчивается на точку (значит overlap уже содержит это)
                        elif idx > 0 and len(processed_chunks) > 0:
                            prev_chunk = processed_chunks[-1]["text"]
                            if prev_chunk.rstrip().endswith("."):
                                # Предыдущий чанк заканчивается точкой, overlap скорее всего содержит начало
                                cleaned_chunk = cleaned_chunk[first_sentence_end + 2:].strip()
                            # Иначе оставляем - лучше сохранить информацию
                
                # Проверяем, что после обработки чанк не стал слишком коротким
                if len(cleaned_chunk) < 50:
                    continue
                
                processed_chunks.append({
                    "chunk_id": f"{original_id}_chunk_{idx}",
                    "original_id": original_id,
                    "annotation": annotation,
                    "tags": tags,
                    "text": cleaned_chunk,
                    "embedding_text": (
                        f"{meta_prefix}\n\n{cleaned_chunk}"
                        if meta_prefix
                        else cleaned_chunk
                    ),
                    "chunk_index": idx,
                    "chunk_count": len(pieces)
                })
            
            records.extend(processed_chunks)
        
        chunks_df = pd.DataFrame(records)
        logger.info("Created %s chunks from %s documents", len(chunks_df), len(df))
        return chunks_df
    
    def generate_embeddings(
        self,
        chunks_df: pd.DataFrame,
        embeddings_file: Path
    ) -> pd.DataFrame:
        """Generate embeddings for chunks with checkpointing."""
        logger.info("Generating embeddings for %s chunks", len(chunks_df))
        embeddings: List[Optional[List[float]]] = []
        checkpoint_file = embeddings_file.with_suffix(".temp.csv")
        start_idx = 0
        
        if checkpoint_file.exists():
            try:
                checkpoint_df = pd.read_csv(checkpoint_file)
                embeddings = checkpoint_df["embedding"].apply(
                    lambda x: ast.literal_eval(x) if isinstance(x, str) else x
                ).tolist()
                start_idx = len(embeddings)
                logger.info("Resuming from checkpoint at %s embeddings", start_idx)
            except Exception as exc:
                logger.warning("Failed to load checkpoint: %s", exc)
                embeddings = []
                start_idx = 0

        for processed, (_, row) in enumerate(
            tqdm(chunks_df.iterrows(), total=len(chunks_df), desc="Generating embeddings"),
            start=1
        ):
            if processed <= start_idx:
                continue
            
            try:
                embedding_source = row.get("embedding_text", row.get("text", ""))
                embedding = self.embedding_client.get_embedding(str(embedding_source))
                embeddings.append(embedding)
            except Exception as exc:
                logger.error(
                    "Failed to create embedding for chunk %s: %s",
                    row.get("chunk_id"),
                    exc
                )
                embeddings.append(None)
            
            if (
                self.embedding_config.checkpoint_interval
                and processed % self.embedding_config.checkpoint_interval == 0
            ):
                temp_df = chunks_df.iloc[:len(embeddings)].copy()
                temp_df["embedding"] = [
                    np.array(vec).tolist() if vec is not None else None
                    for vec in embeddings
                ]
                temp_df.to_csv(checkpoint_file, index=False, encoding="utf-8")
                logger.info(
                    "Checkpoint saved: %s/%s embeddings",
                    len(embeddings),
                    len(chunks_df)
                )
        
        chunks_df["embedding"] = embeddings
        success_count = sum(1 for vec in embeddings if vec is not None)
        logger.info("Successfully generated %s/%s embeddings", success_count, len(embeddings))

        export_df = chunks_df.copy()
        export_df["embedding"] = export_df["embedding"].apply(
            lambda x: np.array(x).tolist() if x is not None else None
        )
        export_df.to_csv(embeddings_file, index=False, encoding="utf-8")
        
        if checkpoint_file.exists():
            checkpoint_file.unlink()
        
        return chunks_df
    
    def build_faiss_index(
        self,
        chunks_df: pd.DataFrame,
        index_file: Path,
        metric: str = "IP",
        normalize: bool = True
    ) -> Tuple[faiss.Index, List[int]]:
        """Build FAISS index from prepared embeddings."""
        embeddings_list: List[np.ndarray] = []
        valid_indices: List[int] = []
        
        for idx, row in chunks_df.iterrows():
            embedding = row["embedding"]
            if embedding is None:
                continue
            try:
                if isinstance(embedding, str):
                    embedding = ast.literal_eval(embedding)
                vec = np.array(embedding, dtype=np.float32)
            except Exception as exc:
                logger.warning(
                    "Failed to parse embedding for chunk %s: %s",
                    row.get("chunk_id", idx),
                    exc
                )
                continue
            if vec.size == 0:
                continue
            embeddings_list.append(vec)
            valid_indices.append(idx)
        
        if not embeddings_list:
            raise ValueError("No valid embeddings found to build FAISS index")
        
        matrix = np.vstack(embeddings_list)
        if normalize:
            faiss.normalize_L2(matrix)
        dimension = matrix.shape[1]
        metric_type = faiss.METRIC_L2 if metric == "L2" else faiss.METRIC_INNER_PRODUCT
        index = faiss.IndexFlat(dimension, metric_type)
        index.add(matrix)
        faiss.write_index(index, str(index_file))

        mapping_file = index_file.with_suffix(".mapping.csv")
        pd.DataFrame(
            {"faiss_idx": range(len(valid_indices)), "chunk_idx": valid_indices}
        ).to_csv(mapping_file, index=False)

        logger.info(
            "Built FAISS index with %s vectors, dimension=%s, metric=%s",
            index.ntotal,
            dimension,
            metric
        )
        return index, valid_indices
    
    def prepare_data(self, train_data_file: str) -> Tuple[pd.DataFrame, faiss.Index, List[int]]:
        cache_key = self._get_cache_key(train_data_file)
        chunks_file = self._chunks_path(cache_key)
        embeddings_file = self._embeddings_path(cache_key)
        index_file = self._index_path(cache_key)

        if embeddings_file.exists() and index_file.exists():
            logger.info("Loading cached embeddings from %s", embeddings_file)
            chunks_df = pd.read_csv(embeddings_file)
            chunks_df["embedding"] = chunks_df["embedding"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            if "embedding_text" not in chunks_df.columns:
                chunks_df["embedding_text"] = chunks_df["text"]
            index = faiss.read_index(str(index_file))
            mapping_file = index_file.with_suffix(".mapping.csv")
            if mapping_file.exists():
                mapping_df = pd.read_csv(mapping_file)
                valid_indices = mapping_df["chunk_idx"].tolist()
            else:
                valid_indices = [
                    idx for idx, row in chunks_df.iterrows()
                    if row["embedding"] is not None
                ]
            logger.info(
                "Loaded %s chunks with %s valid embeddings from cache",
                len(chunks_df),
                len(valid_indices)
            )
            return chunks_df, index, valid_indices
        
        logger.info("Processing training data from scratch")
        df = pd.read_csv(train_data_file)
        chunks_df = self.create_chunks(df)
        chunks_df.to_csv(chunks_file, index=False, encoding="utf-8")
        chunks_df = self.generate_embeddings(chunks_df, embeddings_file)
        index, valid_indices = self.build_faiss_index(chunks_df, index_file)
        return chunks_df, index, valid_indices


# ============================================================================
# МОДУЛЬ ВЕКТОРНОГО ПОИСКА
# ============================================================================


class RetrievalEngine:
    """Поиск релевантных чанков по FAISS с метаданным фоллбэком."""
    
    def __init__(
        self,
        chunks_df: pd.DataFrame,
        index: faiss.Index,
        valid_indices: List[int],
        embedding_client: EmbeddingClient,
        metric: str = "IP"
    ):
        self.chunks_df = chunks_df
        self.index = index
        self.valid_indices = valid_indices
        self.embedding_client = embedding_client
        self.metric = (metric or "IP").upper()
        self._use_inner_product = self.metric != "L2"
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self.min_score = 0.4

        corpus_series = (
            self.chunks_df["embedding_text"]
            if "embedding_text" in self.chunks_df
            else self.chunks_df["text"]
        ).fillna("")
        self._chunk_corpus: List[str] = [str(item) for item in corpus_series.tolist()]

        if "annotation" in self.chunks_df:
            annotations_series = self.chunks_df["annotation"].fillna("")
        else:
            annotations_series = pd.Series([""] * len(self.chunks_df))
        if "tags" in self.chunks_df:
            tags_series = self.chunks_df["tags"].fillna("")
        else:
            tags_series = pd.Series([""] * len(self.chunks_df))

        self._annotations_lower: List[str] = [
            str(value).lower() if isinstance(value, str) else str(value).lower()
            for value in annotations_series
        ]
        self._tags_lower: List[str] = [
            str(value).lower() if isinstance(value, str) else str(value).lower()
            for value in tags_series
        ]

    def search_by_text(
        self,
        query_text: str,
        top_k: int,
        similarity_threshold: Optional[float],
        retrieve_abstract: bool
    ) -> List[Dict[str, Any]]:
        query_embedding = self._get_query_embedding(query_text)
        query_tokens = extract_query_tokens(query_text)

        faiss_hits = self._search_faiss(query_embedding, top_k)
        # Метареранкинг поверх FAISS-результатов
        faiss_hits = self._rerank_hits(faiss_hits, query_tokens)
        results: List[Dict[str, Any]] = []
        used_indices: Set[int] = set()

        for chunk_idx, score in faiss_hits:
            if chunk_idx in used_indices:
                continue
            if score < self.min_score:
                continue
            entry = self._build_entry(
                chunk_idx,
                score,
                retrieve_abstract=retrieve_abstract
            )
            if similarity_threshold is not None and entry["score"] < similarity_threshold:
                continue
            results.append(entry)
            used_indices.add(chunk_idx)
            if len(results) >= top_k:
                break

        if len(results) < top_k:
            fallback_hits = self._fallback_by_metadata(
                query_tokens,
                top_k - len(results),
                used_indices
            )
            for chunk_idx, score in fallback_hits:
                entry = self._build_entry(
                    chunk_idx,
                    score,
                    retrieve_abstract=retrieve_abstract
                )
                results.append(entry)
                used_indices.add(chunk_idx)
                if len(results) >= top_k:
                    break

        return results

    def _search_faiss(
        self,
        query_embedding: np.ndarray,
        top_k: int
    ) -> List[Tuple[int, float]]:
        query_matrix = np.array(query_embedding, dtype=np.float32, copy=True)
        if query_matrix.ndim == 1:
            query_matrix = query_matrix.reshape(1, -1)
        elif query_matrix.ndim != 2:
            query_matrix = query_matrix.reshape(1, -1)
        if self._use_inner_product:
            faiss.normalize_L2(query_matrix)
        k = min(top_k, self.index.ntotal)
        distances, faiss_indices = self.index.search(query_matrix, k)
        hits: List[Tuple[int, float]] = []
        for position, faiss_idx in enumerate(faiss_indices[0]):
            if faiss_idx == -1:
                continue
            chunk_idx = self.valid_indices[faiss_idx]
            raw_score = float(distances[0][position])
            if self._use_inner_product:
                score = max(min(raw_score, 1.0), -1.0)
            else:
                score = 1.0 / (1.0 + raw_score)
            hits.append((chunk_idx, score))
        return hits

    def _compute_meta_boost(
        self,
        text_lower: str,
        annotation_lower: str,
        tags_lower: str,
        query_tokens: Set[str]
    ) -> float:
        """Heuristic meta-boost: give preference to chunks with legal markers, numbers and query matches."""
        boost = 0.0
        # Legal markers and institutions
        legal_markers = [" ст.", "ст.", " фз", "фз-", " нк", " гк", "пск", "асв", "цб", "фнс", "физ", "ук "]
        for marker in legal_markers:
            if marker in text_lower or marker in annotation_lower or marker in tags_lower:
                boost += 1.0
        # Percent and currency
        if "%" in text_lower or "%" in annotation_lower:
            boost += 0.6
        currency_markers = ["₽", " руб", "руб."]
        if any(m in text_lower for m in currency_markers) or any(m in annotation_lower for m in currency_markers):
            boost += 0.6
        # Numbers with % or ₽ patterns
        try:
            if re.search(r"\d+\s*%", text_lower):
                boost += 0.4
            if re.search(r"\d[\d\s]{2,}(?:₽|руб\.?)", text_lower):
                boost += 0.4
        except Exception:
            pass
        # Query token matches
        matches = 0
        for token in query_tokens:
            if token and (token in text_lower or token in annotation_lower or token in tags_lower):
                matches += 1
        boost += min(matches, 5) * 0.3
        return boost

    def _rerank_hits(
        self,
        hits: List[Tuple[int, float]],
        query_tokens: Set[str]
    ) -> List[Tuple[int, float]]:
        """Re-rank FAISS hits by adding a small heuristic meta boost."""
        if not hits:
            return hits
        reweighted: List[Tuple[int, float]] = []
        for chunk_idx, base_score in hits:
            series = self.chunks_df.iloc[chunk_idx]
            text_lower = str(series.get("embedding_text", series.get("text", ""))).lower()
            annotation_lower = str(series.get("annotation", "")).lower()
            tags_lower = str(series.get("tags", "")).lower()
            meta = self._compute_meta_boost(text_lower, annotation_lower, tags_lower, query_tokens)
            # Keep the meta weight small to avoid overpowering vector similarity
            combined = float(base_score) + 0.02 * meta
            reweighted.append((chunk_idx, combined))
        reweighted.sort(key=lambda it: it[1], reverse=True)
        return reweighted

    def _fallback_by_metadata(
        self,
        query_tokens: Set[str],
        limit: int,
        exclude_indices: Set[int]
    ) -> List[Tuple[int, float]]:
        if not query_tokens or limit <= 0:
            return []
        scores: List[Tuple[int, float]] = []
        for idx, (annotation, tags, chunk_text) in enumerate(
            zip(self._annotations_lower, self._tags_lower, self._chunk_corpus)
        ):
            if idx in exclude_indices:
                continue
            meta_score = 0.0
            text_lower = chunk_text.lower()
            for token in query_tokens:
                if token in annotation:
                    meta_score += 1.5
                if token in tags:
                    meta_score += 1.0
                if token in text_lower:
                    meta_score += 0.5
            # Дополнительный буст за юридические маркеры/цифры
            meta_score += 0.5 * self._compute_meta_boost(
                text_lower=text_lower,
                annotation_lower=str(annotation),
                tags_lower=str(tags),
                query_tokens=query_tokens
            )
            if meta_score > 0.0:
                scores.append((idx, meta_score))
        if not scores:
            return []
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:limit]

    def _get_query_embedding(self, query_text: str) -> np.ndarray:
        cached = self._embedding_cache.get(query_text)
        if cached is not None:
            return cached
        vector = np.array(self.embedding_client.get_embedding(query_text), dtype=np.float32).ravel()
        if self._use_inner_product:
            norm = np.linalg.norm(vector)
            if norm:
                vector = vector / norm
        self._embedding_cache[query_text] = vector
        return vector

    def _build_entry(
        self,
        chunk_idx: int,
        score: float,
        retrieve_abstract: bool
    ) -> Dict[str, Any]:
        chunk_series = self.chunks_df.iloc[chunk_idx]
        entry: Dict[str, Any] = {
            "chunk_id": chunk_series.get("chunk_id"),
            "original_id": chunk_series.get("original_id"),
            "text": chunk_series.get("text"),
            "score": score,
            "chunk_index": chunk_series.get("chunk_index"),
        }
        if retrieve_abstract:
            entry["annotation"] = chunk_series.get("annotation", "")
        tags_value = chunk_series.get("tags")
        if tags_value:
            entry["tags"] = tags_value
        return entry


# ============================================================================
# МОДУЛЬ ГЕНЕРАЦИИ ОТВЕТОВ
# ============================================================================


class AnswerGenerator:
    """RAG-генерация ответов с опциональной Fusion-логикой."""
    
    def __init__(
        self,
        retrieval_engine: RetrievalEngine,
        text_gen_client: TextGenClient,
        feature_config: FeatureConfig,
        primary_retrieval: PrimaryRetrievalConfig,
        fusion_config: FusionConfig,
        fusion_retrieval: FusionRetrievalConfig,
        context_config: ContextConfig
    ):
        self.retrieval_engine = retrieval_engine
        self.text_gen_client = text_gen_client
        self.features = feature_config
        self.fusion_config = fusion_config
        self.primary_retrieval = primary_retrieval
        self.fusion_retrieval = fusion_retrieval
        self.context_config = context_config

    async def generate_answer(self, question: str) -> str:
        groups: List[Dict[str, Any]] = []
        primary_query, primary_chunks = await self._retrieve_primary(question)
        if primary_chunks:
            groups.append(
                {"source": "primary", "query": primary_query, "chunks": primary_chunks}
            )
        fusion_enabled = self.features.use_fusion_rag and self.fusion_config.enabled
        if fusion_enabled:
            fusion_groups, fusion_subquestions = await self._retrieve_fusion(question)
        else:
            fusion_groups, fusion_subquestions = [], []
        groups.extend(fusion_groups)
        groups = [group for group in groups if group["chunks"]]

        use_fusion_generation = fusion_enabled and bool(fusion_subquestions)
        generation_params = (
            self.text_gen_client.fusion_generation_params
            if use_fusion_generation
            else None
        )

        question_summary = " ".join(question.strip().split())
        if fusion_subquestions:
            ordered_aspects: List[str] = [
                f"Главный вывод по исходному вопросу: {question_summary}"
            ] + fusion_subquestions
        else:
            ordered_aspects = [
                f"Главный вывод по исходному вопросу: {question_summary}",
                "Практические действия и нормативные основания: последовательность шагов, сроки, суммы, ответственные органы."
            ]

        if groups:
            grouped_chunks = self._select_and_group_chunks(groups)
            context = self._format_context(grouped_chunks)
        else:
            logger.warning("No chunks retrieved for question '%s'", question[:60])
            context = ""

        answer = await self.text_gen_client.generate(
            question=question,
            context=context,
            generation_params=generation_params,
            subquestions=ordered_aspects
        )
        answer = await self._postprocess_answer(
            question,
            context,
            answer,
            generation_params,
            ordered_aspects
        )
        return answer

    async def _retrieve_primary(self, question: str) -> Tuple[str, List[Dict[str, Any]]]:
        query = expand_abbreviations(question)
        chunks = self.retrieval_engine.search_by_text(
            query,
            top_k=self.primary_retrieval.top_k,
            similarity_threshold=self.primary_retrieval.similarity_threshold,
            retrieve_abstract=self.primary_retrieval.retrieve_abstract
        )
        return query, self._tag_chunks(chunks, "primary", query)

    async def _retrieve_fusion(self, question: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        if not (self.features.use_fusion_rag and self.fusion_config.enabled):
            return [], []
        try:
            candidates = await self.text_gen_client.decompose_question(
                question,
                self.fusion_config
            )
        except Exception as exc:
            logger.warning("Fusion decomposition failed: %s", exc)
            return [], []

        normalized_original = question.strip().lower()
        seen: Set[str] = set()
        subquestions: List[str] = []
        for subq in candidates:
            normalized = subq.strip().lower()
            if not normalized or normalized == normalized_original:
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            subquestions.append(subq.strip())

        groups: List[Dict[str, Any]] = []
        for idx, subq in enumerate(subquestions, start=1):
            query = expand_abbreviations(subq)
            chunks = self.retrieval_engine.search_by_text(
                query,
                top_k=self.fusion_retrieval.chunks_per_subquestion,
                similarity_threshold=self.fusion_retrieval.similarity_threshold,
                retrieve_abstract=self.fusion_retrieval.retrieve_abstract
            )
            groups.append(
                {
                    "source": f"fusion_{idx}",
                    "query": query,
                    "chunks": self._tag_chunks(chunks, f"fusion_{idx}", query)
                }
            )
        return groups, subquestions

    def _select_and_group_chunks(
        self,
        groups: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        max_chunks = self.context_config.max_chunks or self.primary_retrieval.top_k
        if max_chunks <= 0:
            return []
        
        prepared_groups: List[Dict[str, Any]] = []
        for group in groups:
            sorted_chunks = sorted(
                (dict(chunk) for chunk in group["chunks"]),
                key=lambda item: float(item.get("score", 0.0) or 0.0),
                reverse=True
            )
            prepared_groups.append(
                {
                    "source": group["source"],
                    "query": group.get("query"),
                    "chunks": sorted_chunks
                }
            )

        if not prepared_groups:
            return []

        source_to_chunks: Dict[str, List[Dict[str, Any]]] = {
            group["source"]: group["chunks"] for group in prepared_groups
        }
        source_to_query: Dict[str, Optional[str]] = {
            group["source"]: group.get("query") for group in prepared_groups
        }

        fusion_groups = [
            group for group in prepared_groups
            if group["source"].startswith("fusion")
        ]
        fusion_groups.sort(
            key=lambda g: int(g["source"].split("_")[1]) if "_" in g["source"] else 0
        )

        other_groups = [
            group for group in prepared_groups
            if group["source"] not in {"primary"} and not group["source"].startswith("fusion")
        ]
        
        selected_chunks: Dict[str, List[Dict[str, Any]]] = {
            group["source"]: [] for group in prepared_groups
        }
        seen: Set[str] = set()
        total_selected = 0
        
        def try_add(source: str, chunk: Dict[str, Any]) -> bool:
            nonlocal total_selected
            if total_selected >= max_chunks:
                return True
            key = self._chunk_identifier(chunk)
            if key in seen:
                return False
            seen.add(key)
            selected_chunks.setdefault(source, []).append(dict(chunk))
            total_selected += 1
            return total_selected >= max_chunks
        
        primary_chunks = source_to_chunks.get("primary", [])
        primary_limit = min(self.context_config.primary_min_chunks, max_chunks)
        for chunk in primary_chunks:
            if try_add("primary", chunk):
                break
            if len(selected_chunks.get("primary", [])) >= primary_limit:
                break
        
        for group in fusion_groups:
            source = group["source"]
            limit = min(
                self.fusion_retrieval.min_chunks_per_subquestion,
                max_chunks - total_selected
            )
            if limit <= 0:
                break
            for chunk in source_to_chunks.get(source, []):
                if try_add(source, chunk):
                    break
                if len(selected_chunks.get(source, [])) >= limit:
                    break
        
        residual: List[Tuple[str, Dict[str, Any]]] = []
        for source, chunks in source_to_chunks.items():
            for chunk in chunks:
                key = self._chunk_identifier(chunk)
                if key not in seen:
                    residual.append((source, chunk))
        residual.sort(
            key=lambda item: float(item[1].get("score", 0.0) or 0.0),
            reverse=True
        )
        for source, chunk in residual:
            if try_add(source, chunk):
                break

        ordered_groups: List[Dict[str, Any]] = []
        if selected_chunks.get("primary"):
            ordered_groups.append(
                {
                    "source": "primary",
                    "query": source_to_query.get("primary"),
                    "chunks": selected_chunks["primary"]
                }
            )
        for group in fusion_groups:
            source = group["source"]
            if selected_chunks.get(source):
                ordered_groups.append(
                    {
                        "source": source,
                        "query": source_to_query.get(source),
                        "chunks": selected_chunks[source]
                    }
                )
        for group in other_groups:
            source = group["source"]
            if selected_chunks.get(source):
                ordered_groups.append(
                    {
                        "source": source,
                        "query": source_to_query.get(source),
                        "chunks": selected_chunks[source]
                    }
                )

        return ordered_groups

    def _format_context(self, groups: List[Dict[str, Any]]) -> str:
        if not groups:
            return ""
        retrieve_abstract = (
            self.primary_retrieval.retrieve_abstract
            or self.fusion_retrieval.retrieve_abstract
        )
        sections: List[str] = []
        for group in groups:
            source = group.get("source", "")
            if source == "primary":
                header = "Основной вопрос"
            elif source.startswith("fusion"):
                try:
                    idx = int(source.split("_")[1])
                    header = f"Подвопрос {idx}"
                except (IndexError, ValueError):
                    header = f"Подвопрос {source}"
            else:
                header = f"Дополнительная группа: {source}"
            block_lines: List[str] = [header]
            origin_query = group.get("query")
            if isinstance(origin_query, str) and origin_query.strip():
                block_lines.append(f"Запрос: {origin_query.strip()}")
            for idx, chunk in enumerate(group.get("chunks", []), start=1):
                chunk_text = str(chunk.get("text", "")).strip()
                if not chunk_text:
                    continue
                block_lines.append(f"Фрагмент {idx}:")
                block_lines.append(chunk_text)
                if retrieve_abstract:
                    annotation = chunk.get("annotation")
                    if isinstance(annotation, str) and annotation.strip():
                        block_lines.append(f"Аннотация: {annotation.strip()}")
            sections.append("\n".join(block_lines))
        return "\n\n-----\n\n".join(section for section in sections if section.strip())

    def _tag_chunks(
        self,
        chunks: List[Dict[str, Any]],
        source: str,
        query: str
    ) -> List[Dict[str, Any]]:
        tagged: List[Dict[str, Any]] = []
        for chunk in chunks:
            tagged_chunk = dict(chunk)
            tagged_chunk["source"] = source
            tagged_chunk["origin_query"] = query
            tagged.append(tagged_chunk)
        return tagged

    def _chunk_identifier(self, chunk: Dict[str, Any]) -> str:
        chunk_id = chunk.get("chunk_id")
        if chunk_id:
            return str(chunk_id)
        original = chunk.get("original_id", "")
        text_hash = hash(chunk.get("text", ""))
        return f"{original}|{text_hash}"

    async def _postprocess_answer(
        self,
        question: str,
        context: str,
        answer: str,
        generation_params: Optional[Dict[str, Any]],
        subquestions: Optional[List[str]]
    ) -> str:
        cleaned = clean_answer(answer)
        if not cleaned:
            logger.warning("Empty answer after first attempt, retrying без контекста.")
            answer = await self.text_gen_client.generate(
                question,
                "",
                generation_params=generation_params,
                subquestions=subquestions
            )
            cleaned = clean_answer(answer)
        if cleaned and needs_russian_retry(cleaned):
            logger.warning("Answer lacks Cyrillic characters, retrying with reinforced instruction.")
            forced_question = (
                f"{question}\n\n"
                "Ответь строго на русском языке и сохрани требуемый структурированный Markdown-формат "
                "(заголовок `###`, блоки `####`, маркированные списки и финальный дисклеймер). "
                "Соблюдай перечисленные подзадачи и нумерацию блоков."
            )
            answer = await self.text_gen_client.generate(
                forced_question,
                context,
                generation_params=generation_params,
                subquestions=subquestions
            )
            cleaned = clean_answer(answer)
        if cleaned and contains_forbidden_reference(cleaned):
            logger.warning("Answer содержит запрещённые ссылки, повторяю без них.")
            forced_question = (
                f"{question}\n\n"
                "Ответь строго на русском языке, сохрани структурированный Markdown-формат "
                "(заголовок `###`, блоки `####`, маркированные списки и финальный дисклеймер), "
                "не ссылайся на контекст и избегай формулировок вроде 'согласно контексту'. "
                "Следуй нумерации и перечню подзадач."
            )
            answer = await self.text_gen_client.generate(
                forced_question,
                context,
                generation_params=generation_params,
                subquestions=subquestions
            )
            cleaned = clean_answer(answer)
        # Финальная нормализация для стабильного CSV-вывода
        return normalize_answer_text(cleaned)


# ============================================================================
# ХЕЛПЕРЫ ДЛЯ ПАЙПЛАЙНА
# ============================================================================


def initialize_clients(config: PipelineConfig) -> Tuple[EmbeddingClient, TextGenClient]:
    logger.info("Initializing OpenAI clients")
    base_embedding_client = OpenAI(
        base_url=config.api.embedding_base_url,
        api_key=config.api.embedding_key,
        max_retries=config.retry.max_attempts
    )
    base_answer_client = AsyncOpenAI(
        base_url=config.api.llm_base_url,
        api_key=config.api.llm_key,
        max_retries=config.retry.max_attempts
    )
    embedding_client = EmbeddingClient(base_embedding_client, config.embedding)
    text_gen_client = TextGenClient(base_answer_client, config.prompts, config.llm)
    return embedding_client, text_gen_client


def prepare_corpus(
    config: PipelineConfig,
    embedding_client: EmbeddingClient
) -> Tuple[pd.DataFrame, faiss.Index, List[int]]:
    logger.info("Preparing knowledge corpus (chunking + embeddings + FAISS)")
    preprocessor = DataPreprocessor(
        embedding_client,
        config.chunking,
        config.embedding,
        config.paths.cache_dir
    )
    return preprocessor.prepare_data(config.paths.train_data)


def load_questions(path: str) -> pd.DataFrame:
    logger.info("Loading questions from %s", path)
    return pd.read_csv(path)


def save_submission(df: pd.DataFrame, path: str) -> None:
    df.to_csv(
        path,
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL
    )
    logger.info("Saved submission to %s", path)


async def process_question_async(
    question: str,
    generator: AnswerGenerator,
    semaphore: asyncio.Semaphore
) -> str:
    async with semaphore:
        try:
            answer = await generator.generate_answer(question)
            return clean_answer(answer)
        except Exception as exc:
            logger.error("Error processing question '%s': %s", question[:80], exc)
            return ""


async def main_async(config: PipelineConfig) -> None:
    embedding_client, text_gen_client = initialize_clients(config)
    chunks_df, faiss_index, valid_indices = prepare_corpus(config, embedding_client)
    retrieval_engine = RetrievalEngine(
        chunks_df,
        faiss_index,
        valid_indices,
        embedding_client
    )
    generator = AnswerGenerator(
        retrieval_engine,
        text_gen_client,
        config.features,
        config.primary_retrieval,
        config.fusion,
        config.fusion_retrieval,
        config.context
    )
    questions_df = load_questions(config.paths.questions)
    questions = questions_df["Вопрос"].tolist()
    logger.info("Processing %s questions", len(questions))
    semaphore = asyncio.Semaphore(config.concurrency.max_concurrent_requests)
    tasks = [
        process_question_async(question, generator, semaphore)
        for question in questions
    ]
    answers = await asyncio.gather(*tasks)
    questions_df["Ответы на вопрос"] = answers
    save_submission(questions_df, config.paths.submission)
    logger.info("Pipeline completed successfully")


if __name__ == "__main__":
    asyncio.run(main_async(CONFIG))

