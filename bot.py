"""
Telegram-бот для классификации эмоций по голосовым сообщениям.
Использует обученную модель из train.py (EmotionClassifier + predict).

Запуск:
    pip install python-telegram-bot
    set BOT_TOKEN=твой_токен   (Windows)
    python bot.py
"""

import os
import tempfile
import torch
from transformers import Wav2Vec2Processor

from train import (
    EmotionClassifier,
    predict,
    CONFIG,
    NUM_CLASSES,
)

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

# ─────────────────────────────────────────────
# Загрузка модели один раз при старте
# ─────────────────────────────────────────────
BOT_TOKEN = os.environ.get("BOT_TOKEN", "ВСТАВЬ_ТОКЕН_СЮДА")
MODEL_PATH = os.path.join(CONFIG["output_dir"], "best_model.pt")

EMOJI = {
    "neutral": "😐", "happy": "😊", "sad": "😢",
    "angry": "😠", "fearful": "😨", "disgust": "🤢",
}
RU = {
    "neutral": "нейтральность", "happy": "радость", "sad": "грусть",
    "angry": "гнев", "fearful": "страх", "disgust": "отвращение",
}

print("Загрузка модели...")
device = CONFIG["device"]
processor = Wav2Vec2Processor.from_pretrained(CONFIG["model_name"])
model = EmotionClassifier(NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(f"Модель загружена. Device: {device}")


# ─────────────────────────────────────────────
# Handlers
# ─────────────────────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Привет! Отправь голосовое сообщение или аудиофайл — "
        "я определю эмоцию.\n\n"
        "Распознаю: нейтральность, радость, грусть, гнев, страх, отвращение."
    )


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    tg_file = None

    if msg.voice:
        tg_file = await msg.voice.get_file()
    elif msg.audio:
        tg_file = await msg.audio.get_file()
    elif msg.document and msg.document.mime_type and "audio" in msg.document.mime_type:
        tg_file = await msg.document.get_file()

    if tg_file is None:
        await msg.reply_text("Пришли голосовое или аудиофайл.")
        return

    await msg.reply_chat_action("typing")

    # Скачиваем во временный файл
    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        await tg_file.download_to_drive(tmp_path)
        result = predict(tmp_path, model, processor)

        emo = result["emotion"]
        conf = result["confidence"] * 100
        emoji = EMOJI.get(emo, "")
        ru = RU.get(emo, emo)

        # Топ-3 по вероятности
        probs = sorted(result["probabilities"].items(), key=lambda x: -x[1])[:3]
        top3 = "\n".join(
            f"  {EMOJI.get(k,'')} {RU.get(k,k)}: {v*100:.1f}%" for k, v in probs
        )

        await msg.reply_text(
            f"{emoji} *{ru}* — уверенность {conf:.1f}%\n\n"
            f"Топ-3:\n{top3}",
            parse_mode="Markdown",
        )
    except Exception as e:
        await msg.reply_text(f"Ошибка обработки: {e}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def main():
    if BOT_TOKEN == "ВСТАВЬ_ТОКЕН_СЮДА":
        raise SystemExit("Задай BOT_TOKEN: переменная окружения или впиши в код.")

    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(
        filters.VOICE | filters.AUDIO | filters.Document.AUDIO,
        handle_audio,
    ))
    print("Бот запущен. Ctrl+C для остановки.")
    app.run_polling()


if __name__ == "__main__":
    main()
