# Speech Emotion Recognition (wav2vec 2.0)

Классификация эмоций пользователей по коротким аудиозаписям на основе дообученной модели wav2vec 2.0. Проект распознаёт 6 эмоций (нейтральность, радость, грусть, гнев, страх, отвращение) из сырого аудиосигнала без промежуточного транскрибирования.

## Результаты

| Метрика | Значение |
|---|---|
| Accuracy (val) | ~76% |
| Weighted F1 | ~0.74 |
| Baseline (MFCC + SVM) | 60–70% |
| Inference (GPU) | 30–50 мс |

## Архитектура

- **Backbone:** facebook/wav2vec2-base (свёрточный энкодер заморожен, 12 трансформерных слоёв, hidden size 768)
- **Голова:** MLP 768 → 256 → 128 → 6
- **Агрегация:** mean pooling по временному измерению

## Датасеты

- **RAVDESS** — 7356 записей, 24 актёра
- **CREMA-D** — 7442 записи, 91 актёр
- После объединения и маппинга классов: ~9000 записей, 6 классов

## Установка

```bash
git clone https://github.com/<username>/<repo>.git
cd <repo>
python -m venv env
env\Scripts\activate        # Windows
# source env/bin/activate   # Linux/Mac
pip install -r requirements.txt
```

> Требуется Python 3.10+

## Модель

Обученные веса (378 МБ) не хранятся в репозитории.

1. Скачать: https://drive.google.com/uc?export=download&id=1krwAhq_rN2Eg8Mc5_pMmau6QesLpP-1O
2. Положить в: `checkpoints/best_model.pt`

## Запуск

```bash
python train.py    # обучение
```

> TODO: добавить скрипт инференса / Telegram-бота

## Структура проекта

```
.
├── checkpoints/        # веса модели (не в git, см. раздел «Модель»)
├── train.py            # обучение
├── requirements.txt
└── README.md
```
