# [Книга][Кимоти Абхинав] Простое руководство по RAG [RUS, 2026]

<img src="./img/book-cover.png" alt="Простое руководство по RAG" height="400px" align="right">

[Book][Abhinav Kimothi] A Simple Guide to Retrieval Augmented Generation [ENG, 2025]

**Оригинальный репо:**  
https://github.com/abhinav-kimothi/A-Simple-Guide-to-RAG

<br/>

**Простое руководство по дополненной генерации.**

Технология Retrieval Augmented Generation (RAG) позволяет значительно повысить точность и надежность генеративных моделей искусственного интеллекта. Вы получите четкое понимание основ RAG, изучив ключевые компоненты и стратегии построения эффективной системы.

Все про RAG:

- Компоненты системы
- База знаний
- Конвейер индексирования и генерации
- Оценка системы
- Расширенные стратегии
- Инструменты, технологии и фреймворки

Конкретные инструкции по применению концепции RAG в реальных проектах делают книгу незаменимым ресурсом для инженеров, разработчиков и всех желающих освоить современные технологии генеративного искусственного интеллекта. Читатели смогут ознакомиться с множеством примеров кода на Python и приобрести ценные навыки для успешного внедрения RAG-технологий в практику, расширяя профессиональные горизонты.

Книга идеально подходит для самостоятельного освоения материала и может служить справочным пособием для опытных профессионалов. После ее прочтения вы будете готовы внедрять инновационные решения в сфере искусственного интеллекта и развивать карьеру в динамично меняющемся мире AI-технологий.

<br/>

## Краткое содержание

### ЧАСТЬ 1. ОСНОВЫ

- **01.** LLM и необходимость RAG
- **02.** RAG-системы и их проектирование

### ЧАСТЬ 2. СОЗДАНИЕ RAG-СИСТЕМ

- :white_check_mark: :book: :hammer_and_wrench: **03.** Пайплайн индексации: создание базы знаний для RAG
- :white_check_mark: :book: :hammer_and_wrench: **04.** Пайплайн генерации: создание контекстных ответов с помощью LLM
- :white_check_mark: :book: :hammer_and_wrench: **05.** Оценка RAG: точность, релевантность и достоверность

### ЧАСТЬ 3. RAG В ПРОДАКШЕНЕ

- :warning: :book: :hammer_and_wrench: **06.** Процесс развития RAG-систем: наивный, продвинутый и модульный RAG
- **07.** Эволюция стека RAGOps

### ЧАСТЬ 4. ДОПОЛНИТЕЛЬНЫЕ СООБРАЖЕНИЯ

- **08.** Варианты RAG: графовый, мультимодальный, агентный и другие
- **09.** Общая схема разработки RAG и направления для дальнейшего изучения

<br/>

### Подготовка окружения для запуска примеров

```shell
$ git clone https://github.com/webmakaka/A-Simple-Guide-to-RAG.git
$ cd A-Simple-Guide-to-RAG/
```

<br/>

```shell
// Эта команда устанавливает uv
$ curl -LsSf https://astral.sh/uv/install.sh | sh
```

<br/>

```shell
$ uv venv --python 3.12
$ uv pip install -r requirements.txt
```

<br/>

```shell
// Проверка доступности CUDA
$ uv run python -c "import torch; print('CUDA доступна:', torch.cuda.is_available()); print('Видеокарта:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'не найдена')"
```

```
CUDA доступна: True
Видеокарта: NVIDIA GeForce GTX 1650
```

<br/>

```shell
// Загружаем заранее модель, чтобы не ждать
$ HF_HUB_ENABLE_HF_TRANSFER=1 hf download Qwen/Qwen3-Embedding-0.6B
```

<br/>

```shell
$ cp .env.template .env
```

<br/>

Заполняем API_KEY

<br/>

```shell
$ code .
```

<br/>

## Запуск локальной модели qwen3:1.7b:

```shell
$ curl -fsSL https://ollama.com/install.sh | sh
$ ollama pull qwen3:1.7b
```

<br/>

```shell
$ ollama run qwen3:1.7b ""
```

<br/>

```shell
// Нужно, чтобы моделька полностью помещалась в GPU
$ ollama ps
NAME          ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL
qwen3:1.7b    8f68893c685c    1.7 GB    100% GPU     4096       llamacpp    4 minutes from now
```

<br/>

```shell
// Инфа по загрузке видео карты
$ nvidia-smi
```
