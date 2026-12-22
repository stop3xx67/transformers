# Sentiment Analysis with BERT

## Описание проекта

Проект по классификации тональности англоязычных отзывов
на фильмы с использованием трансформерной модели BERT.

В рамках проекта реализованы два подхода:

- Baseline — извлечение CLS-эмбеддингов из предобученного BERT
  и обучение Logistic Regression без изменения весов трансформера.
- Fine-tuning — дообучение BERT непосредственно
  на задаче бинарной классификации отзывов.

Также реализованы анализ ошибок, сравнение моделей
и REST API для выполнения инференса.

## Датасет

IMDB Movie Reviews Dataset — 50 000 размеченных отзывов.

Классы:
- 0 — Negative
- 1 — Positive

Разделение данных:
- Train: 40 000 отзывов (80%)
- Validation: 10 000 отзывов (20%)
- Random state: 42
- Stratified split

## Параметры обучения

- Model: bert-base-uncased
- Optimizer: AdamW
- Learning rate: 2e-5
- Batch size: 16
- Max sequence length: 128
- Epochs: 5
- Loss function: CrossEntropyLoss

## Результаты

| Model | Macro F1 | Accuracy |
|---|---:|---:|
| Baseline (BERT + Logistic Regression) | 0.8173 | 0.8173 |
| Fine-tuned BERT | 0.8948 | 0.8948 |

Относительное улучшение Macro F1: 9.49%.

Абсолютное улучшение Accuracy: 7.75 процентного пункта.

Количество ошибок сократилось с 1827 до 1052.

## Анализ ошибок

Проведён анализ False Positive и False Negative.

Средняя длина всех отзывов: 1305 символов.
Средняя длина ошибочно классифицированных отзывов: 1679 символов.

Ошибочно классифицированные отзывы в среднем на 28.7% длиннее.

Возможной причиной является ограничение входной
последовательности до 128 токенов, из-за которого
модель может терять важный контекст.

Подробный анализ представлен в error_analysis.txt.

## Confusion Matrix

### Baseline

![Baseline](graphics/confusion_matrix_baseline.png)

### Fine-tuned BERT

![Fine-tuned](graphics/confusion_matrix_finetuned.png)

## Структура проекта

- main.py — изучение токенизации и трансформеров.
- day3.py — анализ механизма Attention.
- day4.py — обучение baseline модели.
- day5.py — fine-tuning BERT.
- day6.py — инференс и сравнение моделей.
- day7.py — анализ ошибок.
- prepairing_data.py — подготовка данных.
- api.py — REST API на FastAPI.
- fine_tuned_model/ — сохранённая модель и токенизатор.
- baseline_model.pkl — обученная Logistic Regression.
- baseline_results.txt — метрики baseline.
- fine_tuned_results.txt — метрики fine-tuned модели.
- comparison_results.txt — сравнение моделей.
- error_analysis.txt — анализ ошибок.
- test_predictions.csv — предсказания на тестовых данных.
- graphics/ — визуализация результатов.
- dataset/ — исходный датасет.

## Установка и запуск

Клонирование репозитория:

```bash
git lfs install
git clone https://github.com/stop3xx67/transformers.git
cd transformers
git lfs pull
```

Установка зависимостей:

```bash
pip install torch transformers pandas numpy scikit-learn matplotlib seaborn joblib fastapi uvicorn
```

Запуск API:

```bash
uvicorn api:app --reload
```

Swagger UI доступен по адресу:

http://127.0.0.1:8000/docs

## Использование API

Endpoint: POST /predict

Пример запроса:

```json
{
    "text": "I definitely liked this film!"
}
```

Пример ответа:

```json
{
    "prediction": "Positive",
    "probabilities": {
        "Negative": 0.0044,
        "Positive": 0.9956
    }
}
```

## Использование модели напрямую

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    './fine_tuned_model'
)

tokenizer = AutoTokenizer.from_pretrained(
    './fine_tuned_model'
)

model.eval()

inputs = tokenizer(
    "This movie was fantastic!",
    truncation=True,
    max_length=128,
    return_tensors='pt'
)

with torch.no_grad():
    outputs = model(**inputs)

probs = torch.softmax(outputs.logits, dim=1)
prediction = torch.argmax(probs, dim=1).item()

label_map = {0: 'Negative', 1: 'Positive'}

print(label_map[prediction])
print(probs)
```

## Используемые технологии

- Python
- PyTorch
- Hugging Face Transformers
- BERT
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- FastAPI
- Pydantic
- Uvicorn
- Git LFS

## Возможные улучшения

- Увеличение максимальной длины входной последовательности.
- Подбор гиперпараметров обучения.
- Использование Early Stopping.
- Выделение независимой тестовой выборки.
- Оптимизация скорости инференса.
- Контейнеризация приложения с Docker.
- Добавление автоматизированных тестов.