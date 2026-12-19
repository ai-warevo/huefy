<div align="center">
  <img src="logo.svg" alt="huefy logo" width="140" height="140" />
  <h1>huefy</h1>
  <p><strong>Нейросетевой фонетический редупликатор русских слов и фраз</strong></p>
  <p>
    <img src="https://shields.io/badge/Python-3.12+-F59E0B?style=flat-square&logo=python&logoColor=white" alt="Python" />
    <img src="https://shields.io/badge/uv-workspace-8B5CF6?style=flat-square" alt="uv workspace" />
    <img src="https://shields.io/badge/Fine--tuning-SFT%20%2B%20LoRA-EC4899?style=flat-square" alt="SFT + LoRA" />
    <img src="https://shields.io/badge/Format-GGUF%20(q4__k__m)-8B5CF6?style=flat-square" alt="GGUF" />
  </p>
  <p>
    <a href="https://huggingface.co/loktionov129/huefy.model">
      <img src="https://shields.io/badge/🤗_Model-loktionov129%2Fhuefy.model-F59E0B?style=flat-square" alt="HF Model" />
    </a>
    <a href="https://huggingface.co/datasets/loktionov129/huefy.dataset">
      <img src="https://shields.io/badge/🤗_Dataset-loktionov129%2Fhuefy.dataset-EC4899?style=flat-square" alt="HF Dataset" />
    </a>
  </p>
</div>

---

> Учебно-исследовательский пет-проект: генерация синтетического датасета, дообучение LLM через **SFT + LoRA** на выделение смыслового ядра из фраз, экспорт в **GGUF (`q4_k_m`)** и Telegram-бот, который отвечает через `llama-server`.

- **Готовая модель (GGUF):** [huggingface.co/loktionov129/huefy.model](https://huggingface.co/loktionov129/huefy.model)
- **Обучающий датасет (1.5k строк):** [huggingface.co/datasets/loktionov129/huefy.dataset](https://huggingface.co/datasets/loktionov129/huefy.dataset)

## Правила преобразования

1. Слово приводится к нижнему регистру.
2. Находится первая гласная (`аеёиоуыэюя`).
3. В начало добавляется «ху», после неё — йотированная версия первой гласной (`а→я, о→ё, у→ю, э→е, ы→и`; `я, ё, ю, е, и` остаются без изменений).
4. Остаток слова сохраняется без изменений (если гласных нет — добавляется префикс `хуе`).
5. Если на вход подана фраза из нескольких слов — модель выделяет смысловое ядро (главное слово) и возвращает только его в преобразованном виде.

Примеры: `пицца` → `хуицца`, `молоко` → `хуёлоко`, `компьютер` → `хуёмпьютер`, `вкусная горячая пицца` → `хуицца`.

## Архитектура: uv workspace

Репозиторий — единый `uv workspace` с общим `uv.lock`. В `src/` три независимых пакета:

```
src/
├── huefy_core/              # без сетевого I/O и ML; зависит только от pymorphy3
│   ├── pyproject.toml
│   ├── __init__.py
│   ├── phonetics.py         # huefy()
│   ├── lexicon.py           # словари NOUNS / VERBS / ADJECTIVES / ADVERBS
│   ├── dataset.py           # PhraseGenerator, ChatSample, generate_dataset
│   └── config.py            # DatasetConfig
├── huefy_ml/                # обучение и экспорт; зависит от huefy-core + torch/unsloth
│   ├── pyproject.toml
│   ├── __init__.py
│   ├── config.py            # TrainConfig
│   ├── trainer.py           # run_training, export_gguf
│   └── cli.py               # console script huefy-ml
└── huefy_bot/               # Telegram-бот; зависит от huefy-core + aiogram/httpx
    ├── pyproject.toml
    ├── __init__.py
    ├── config.py            # BotSettings (pydantic-settings)
    ├── settings.py          # runtime-настройки по chat_id
    ├── llm_client.py        # LLMClient на httpx.AsyncClient
    ├── handlers.py          # /start, /help, /settings, /mute, /unmute и текст
    └── __main__.py          # console script huefy-bot
```

Контракты зависимостей проверяются `import-linter`:

- `huefy_core` не импортирует `aiogram`, `httpx`, `torch`, `unsloth`, `huefy_ml`, `huefy_bot`.
- `huefy_ml` и `huefy_bot` полностью независимы друг от друга.

Каталог каждого пакета одновременно является его пакетом импорта (`src/huefy_core` → `import huefy_core`), поэтому пакеты собираются и устанавливаются по отдельности.

## Установка

Нужны Python 3.12+ и [uv](https://docs.astral.sh/uv/).

Полное окружение (включая `torch`, `unsloth` и другие ML-зависимости):

```bash
uv sync --all-packages
```

Лёгкое окружение только для `huefy_core` и `huefy_bot` (без CUDA и ML):

```bash
uv sync --package huefy --package huefy-core --package huefy-bot
```

Второй вариант удобен для тестов, линтеров и разработки бота: `huefy_ml` проверяется статически, но тяжёлые зависимости не ставятся.

## Датасет и обучение

```bash
uv run --no-sync huefy-ml dataset   # huefy.dataset/train.jsonl
uv run --no-sync huefy-ml train     # huefy.model/huefy.q4_k_m.gguf
```

Подкоманда `dataset` поддерживает `-o/--output`, `-n/--samples-per-task`, `--seed`;
`train` — `--data`, `--output-dir`, `--base-model`, `--epochs`, `--seed`.
Смотрите `huefy-ml <команда> --help`.

Рядом с `train.jsonl` генератор пишет `train.meta.json` (sidecar, не попадает в выборку) с версией `huefy_core`, `seed`, `samples_per_task`, числом примеров и `sha256` самого JSONL. `huefy-ml train` читает эти метаданные и логирует версию ядра, из которого выращен датасет.

## Telegram-бот

Бот общается с OpenAI-совместимым `llama-server` по `/v1/chat/completions` и отвечает на **любое** текстовое сообщение в личных (`private`) чатах. В группах (`group`, `supergroup`) бот отвечает вероятностно и только на подходящие сообщения: с учётом длины, отсутствия ссылок, морфологического фильтра (существительные, прилагательные, глаголы; имена собственные исключаются), кулдауна и вероятности. Прямое обращение (реплай на сообщение бота или упоминание `@bot`) обрабатывается всегда. Если LLM недоступен, используется локальное преобразование `huefy()` по последнему слову фразы.

В групповых и супергрупповых чатах команда `/settings` управляет настройками бота для текущего чата. Без аргументов она показывает все текущие значения и доступные ключи; `/settings <ключ> <значение>` меняет ровно одну настройку, а `/settings reset` возвращает значения из `BotSettings` по умолчанию. Доступны ключи:

| Ключ | Значение |
|---|---|
| `group_reply_prob` | Вероятность случайного ответа, `0.0..1.0` (псевдоним `chance` принимает проценты `0..100`) |
| `group_cooldown_sec` | Минимальная пауза между ответами в чате, секунд, `>= 0` |
| `group_min_text_len` | Минимальная длина сообщения, `>= 0` |
| `group_max_text_len` | Максимальная длина сообщения, `>= 0` |
| `group_min_word_len` | Минимальная длина знаменательного слова, `>= 0` |

Значения проверяются по типу и границам, а также по ограничению `group_min_text_len <= group_max_text_len`. Настройки действуют только для того чата, где вызвана команда; в личных чатах команда недоступна.

Команды `/mute [минуты]` и `/unmute` управляют молчанием бота в групповом чате. `/mute` без аргумента ставит мут на 30 минут, `/mute 15` — на 15 минут (допустимый диапазон 1..1440). Пока мут активен, бот полностью игнорирует сообщения в этом чате, включая упоминания и реплаи; по истечении времени он снова начинает отвечать. `/unmute` снимает мут досрочно. В личных чатах обе команды недоступны. Настройки `/settings`, мут и кулдаун сохраняются в JSON-файл `state_path` (по умолчанию `outputs/state.json`) и переживают рестарт бота.

Скопируйте переменные окружения и заполните токен:

```bash
cp .env.example .env
uv run --no-sync huefy-bot
```

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `BOT_TOKEN` | — (обязательна) | Токен Telegram-бота |
| `LLM_BASE_URL` | `http://llama-server:8080/v1` | База OpenAI-совместимого API |
| `LLM_API_KEY` | пусто | Bearer-токен (llama-server можно запускать без него) |
| `LLM_MODEL` | `huefy` | Имя модели в запросе |
| `STATE_PATH` | `outputs/state.json` | JSON-файл состояния бота (настройки чатов, мут, кулдаун) |
| `GROUP_REPLY_PROB` | `0.15` | Вероятность ответа на подходящее сообщение в группе (0.0..1.0) |
| `GROUP_COOLDOWN_SEC` | `60` | Минимальная пауза между ответами бота в одном групповом чате, секунд |
| `GROUP_MIN_TEXT_LEN` | `5` | Минимальная длина сообщения в группе |
| `GROUP_MAX_TEXT_LEN` | `120` | Максимальная длина сообщения в группе |
| `GROUP_MIN_WORD_LEN` | `6` | Минимальная длина знаменательного слова для морфологического фильтра |

Переменные `GROUP_*` задают значения по умолчанию для всех чатов; в конкретной группе их можно переопределить командой `/settings`, а `/settings reset` возвращает к этим значениям.

> **Важно для групп.** По умолчанию Telegram включает **Group Privacy**: бот в группах видит только команды и сообщения с упоминанием. Чтобы бот отвечал на любой текст без тега и реплая, откройте [@BotFather](https://t.me/BotFather) → `/mybots` → ваш бот → **Bot Settings** → **Group Privacy** → **Turn off**. После этого добавьте бота в группу (или переподключите его).

## Docker Compose

Сервисы разделены профилями:

```bash
# Профиль ml: генерация датасета и обучение на GPU -> huefy.model/huefy.q4_k_m.gguf
docker compose --profile ml up --build train

# Профиль bot-cpu: llama-server (CPU) на :8080 + лёгкий контейнер бота
docker compose --profile bot-cpu up --build -d

# Профиль bot-gpu: llama-server (CUDA) на :8080 + лёгкий контейнер бота
docker compose --profile bot-gpu up --build -d
```

Требуется [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) для профиля `ml`.

- `train` — образ на базе PyTorch/CUDA, монтирует `huefy.dataset/`, `huefy.model/`, `outputs/` и кэш Hugging Face.
- `llama-server` — `ghcr.io/ggml-org/llama.cpp:server`, поднимает `huefy.model/huefy.q4_k_m.gguf` на порту `8080` с алиасом `huefy`.
- `bot` — `python:3.12-slim` без CUDA; ставит только `huefy-core` и `huefy-bot`, читает `.env`.

## Релизный образ

`VERSION` задаёт тег образа. Ручной workflow `.github/workflows/on_wfd__release.yml` собирает `Dockerfile.bot`, проверяет импорт под uid `10001` в read-only контейнере и только после этого публикует `ghcr.io/ai-warevo/huefy-bot:<VERSION>` и `:latest`. Пакет в GHCR нужно сделать public после первого push. Модель в образ не входит: продовый стек монтирует её в `llama-server` отдельно.

## Проверки качества

```bash
uv run --no-sync ruff check src tests
uv run --no-sync mypy
PYTHONPATH=src uv run --no-sync lint-imports
uv run --no-sync pytest
```

Конфигурация `ruff` включает `ANN`, `ASYNC`, `PT`, `TRY`, `PERF`, `RUF`; `mypy` работает в `strict`; `pytest` — в `asyncio_mode = "auto"`.
