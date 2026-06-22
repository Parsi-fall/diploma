"""
Emotion Recognition from Speech
Fine-tuning wav2vec2-base on RAVDESS + CREMA-D
"""

import os
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2Model,
    get_linear_schedule_with_warmup
)
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CONFIG = {
    "sample_rate": 16000,
    "max_duration": 5.0,          # seconds — обрезаем/паддим до 5 сек
    "model_name": "facebook/wav2vec2-base",
    "batch_size": 16,
    "epochs": 25,
    "lr": 1e-5,
    "warmup_ratio": 0.1,
    "dropout": 0.3,
    "seed": 42,
    "output_dir": "./checkpoints",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# 6 общих эмоций между RAVDESS и CREMA-D
EMOTION_LABELS = {
    "neutral":   0,
    "happy":     1,
    "sad":       2,
    "angry":     3,
    "fearful":   4,
    "disgust":   5,
}
ID2LABEL = {v: k for k, v in EMOTION_LABELS.items()}
NUM_CLASSES = len(EMOTION_LABELS)

torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])


# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
def parse_ravdess(data_dir: str) -> pd.DataFrame:
    """
    RAVDESS filename format:
    03-01-{emotion}-{intensity}-{statement}-{repetition}-{actor}.wav
    Emotion codes: 01=neutral,02=calm,03=happy,04=sad,05=angry,06=fearful,07=disgust,08=surprised
    """
    ravdess_map = {
        "01": "neutral", "02": "neutral",  # calm → neutral
        "03": "happy",   "04": "sad",
        "05": "angry",   "06": "fearful",
        "07": "disgust",
        # 08 surprised — пропускаем (нет в CREMA-D)
    }
    records = []
    for path in Path(data_dir).rglob("*.wav"):
        parts = path.stem.split("-")
        if len(parts) < 7:
            continue
        emotion_code = parts[2]
        if emotion_code not in ravdess_map:
            continue
        emotion = ravdess_map[emotion_code]
        if emotion not in EMOTION_LABELS:
            continue
        records.append({"path": str(path), "emotion": emotion})
    return pd.DataFrame(records)


def parse_cremad(data_dir: str) -> pd.DataFrame:
    """
    CREMA-D filename format:
    {actorID}_{sentence}_{emotion}_{level}.wav
    Emotion codes: NEU, HAP, SAD, ANG, FEA, DIS
    """
    cremad_map = {
        "NEU": "neutral", "HAP": "happy", "SAD": "sad",
        "ANG": "angry",   "FEA": "fearful", "DIS": "disgust",
    }
    records = []
    for path in Path(data_dir).rglob("*.wav"):
        parts = path.stem.split("_")
        if len(parts) < 3:
            continue
        emotion_code = parts[2]
        if emotion_code not in cremad_map:
            continue
        emotion = cremad_map[emotion_code]
        records.append({"path": str(path), "emotion": emotion})
    return pd.DataFrame(records)


def load_dataset(ravdess_dir: str = None, cremad_dir: str = None) -> pd.DataFrame:
    dfs = []
    if ravdess_dir and Path(ravdess_dir).exists():
        df = parse_ravdess(ravdess_dir)
        print(f"RAVDESS: {len(df)} samples")
        dfs.append(df)
    if cremad_dir and Path(cremad_dir).exists():
        df = parse_cremad(cremad_dir)
        print(f"CREMA-D: {len(df)} samples")
        dfs.append(df)
    if not dfs:
        raise ValueError("Укажи хотя бы одну директорию с датасетом")
    df = pd.concat(dfs, ignore_index=True)
    df["label"] = df["emotion"].map(EMOTION_LABELS)
    print(f"\nИтого: {len(df)} samples, {NUM_CLASSES} классов")
    print(df["emotion"].value_counts())
    return df


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class SpeechEmotionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, processor: Wav2Vec2Processor, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.augment = augment
        self.max_length = int(CONFIG["sample_rate"] * CONFIG["max_duration"])

    def __len__(self):
        return len(self.df)

    def _load_audio(self, path: str) -> np.ndarray:
        audio, _ = librosa.load(path, sr=CONFIG["sample_rate"], mono=True)
        # Trim silence
        audio, _ = librosa.effects.trim(audio, top_db=20)
        # Pad or truncate
        if len(audio) < self.max_length:
            audio = np.pad(audio, (0, self.max_length - len(audio)))
        else:
            audio = audio[:self.max_length]
        return audio.astype(np.float32)

    def _augment(self, audio: np.ndarray) -> np.ndarray:
        # Gaussian noise
        if np.random.rand() < 0.5:
            audio += np.random.normal(0, 0.005, audio.shape).astype(np.float32)
        # Time shift
        if np.random.rand() < 0.5:
            shift = np.random.randint(-1600, 1600)
            audio = np.roll(audio, shift)
        # Speed perturbation
        if np.random.rand() < 0.3:
            rate = np.random.uniform(0.9, 1.1)
            audio = librosa.effects.time_stretch(audio, rate=rate)
            if len(audio) < self.max_length:
                audio = np.pad(audio, (0, self.max_length - len(audio)))
            else:
                audio = audio[:self.max_length]
        return audio

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio = self._load_audio(row["path"])
        if self.augment:
            audio = self._augment(audio)

        inputs = self.processor(
            audio,
            sampling_rate=CONFIG["sample_rate"],
            return_tensors="pt",
            padding=False,
        )
        input_values = inputs.input_values.squeeze(0)
        label = torch.tensor(row["label"], dtype=torch.long)
        return input_values, label


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
class EmotionClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(CONFIG["model_name"])

        # Замораживаем feature extractor (CNN часть) — обучаем только transformer
        self.wav2vec2.feature_extractor._freeze_parameters()

        hidden_size = self.wav2vec2.config.hidden_size  # 768 для base

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(CONFIG["dropout"]),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(CONFIG["dropout"]),
            nn.Linear(128, num_classes),
        )

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        outputs = self.wav2vec2(input_values)
        # Mean pooling по временному измерению
        hidden_states = outputs.last_hidden_state  # (B, T, 768)
        pooled = hidden_states.mean(dim=1)          # (B, 768)
        logits = self.classifier(pooled)
        return logits


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
def collate_fn(batch):
    input_values, labels = zip(*batch)
    max_len = max(x.shape[0] for x in input_values)
    padded = torch.zeros(len(input_values), max_len)
    for i, x in enumerate(input_values):
        padded[i, :x.shape[0]] = x
    return padded, torch.stack(labels)


def train_epoch(model, loader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss, preds_all, labels_all = 0, [], []
    for input_values, labels in tqdm(loader, desc="Train", leave=False):
        input_values, labels = input_values.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(input_values)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        preds_all.extend(logits.argmax(-1).cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    acc = accuracy_score(labels_all, preds_all)
    return total_loss / len(loader), acc


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, preds_all, labels_all = 0, [], []
    for input_values, labels in tqdm(loader, desc="Eval ", leave=False):
        input_values, labels = input_values.to(device), labels.to(device)
        logits = model(input_values)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        preds_all.extend(logits.argmax(-1).cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    acc = accuracy_score(labels_all, preds_all)
    f1 = f1_score(labels_all, preds_all, average="weighted")
    return total_loss / len(loader), acc, f1, preds_all, labels_all


def plot_confusion_matrix(labels, preds, save_path: str):
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=list(EMOTION_LABELS.keys()),
        yticklabels=list(EMOTION_LABELS.keys()), ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (normalized)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix сохранена: {save_path}")


def plot_history(history: dict, save_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="train")
    ax1.plot(history["val_loss"], label="val")
    ax1.set_title("Loss")
    ax1.legend()
    ax2.plot(history["train_acc"], label="train")
    ax2.plot(history["val_acc"], label="val")
    ax2.set_title("Accuracy")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def train(ravdess_dir: str = None, cremad_dir: str = None):
    device = CONFIG["device"]
    print(f"Device: {device}")
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # Data
    df = load_dataset(ravdess_dir, cremad_dir)
    train_df, val_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=CONFIG["seed"]
    )
    print(f"Train: {len(train_df)} | Val: {len(val_df)}")

    processor = Wav2Vec2Processor.from_pretrained(CONFIG["model_name"])

    train_ds = SpeechEmotionDataset(train_df, processor, augment=True)
    val_ds   = SpeechEmotionDataset(val_df,   processor, augment=False)

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"],
                              shuffle=True,  collate_fn=collate_fn, num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=CONFIG["batch_size"],
                              shuffle=False, collate_fn=collate_fn, num_workers=4)

    # Model
    model = EmotionClassifier(NUM_CLASSES).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {total_params:,}")

    # Class weights для несбалансированных датасетов
    counts = train_df["label"].value_counts().sort_index().values
    weights = torch.tensor(1.0 / counts, dtype=torch.float32).to(device)
    weights = weights / weights.sum() * NUM_CLASSES
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=0.01)
    total_steps = len(train_loader) * CONFIG["epochs"]
    warmup_steps = int(total_steps * CONFIG["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Training loop
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, CONFIG["epochs"] + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        val_loss, val_acc, val_f1, val_preds, val_labels = eval_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:02d} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{CONFIG['output_dir']}/best_model.pt")
            print(f"  → Лучшая модель сохранена (val_acc={val_acc:.4f})")

    print(f"\nЛучший val_acc: {best_val_acc:.4f}")

    # Plots
    plot_history(history, f"{CONFIG['output_dir']}/training_history.png")

    # Загружаем лучшую модель для финальной confusion matrix
    model.load_state_dict(torch.load(f"{CONFIG['output_dir']}/best_model.pt"))
    _, _, _, final_preds, final_labels = eval_epoch(model, val_loader, criterion, device)
    plot_confusion_matrix(final_labels, final_preds, f"{CONFIG['output_dir']}/confusion_matrix.png")

    # Сохраняем конфиг и метрики
    results = {
        "best_val_acc": best_val_acc,
        "val_f1": f1_score(final_labels, final_preds, average="weighted"),
        "config": CONFIG,
        "labels": EMOTION_LABELS,
    }
    with open(f"{CONFIG['output_dir']}/results.json", "w") as f:
        json.dump(results, f, indent=2)

    return model, processor


# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
def predict(audio_path: str, model: EmotionClassifier, processor: Wav2Vec2Processor) -> dict:
    """Предсказать эмоцию для одного аудиофайла"""
    device = CONFIG["device"]
    model.eval()

    audio, _ = librosa.load(audio_path, sr=CONFIG["sample_rate"], mono=True)
    audio, _ = librosa.effects.trim(audio, top_db=20)
    max_length = int(CONFIG["sample_rate"] * CONFIG["max_duration"])
    if len(audio) < max_length:
        audio = np.pad(audio, (0, max_length - len(audio)))
    else:
        audio = audio[:max_length]

    inputs = processor(audio, sampling_rate=CONFIG["sample_rate"], return_tensors="pt")
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    pred_id = probs.argmax()
    return {
        "emotion": ID2LABEL[pred_id],
        "confidence": float(probs[pred_id]),
        "probabilities": {ID2LABEL[i]: float(p) for i, p in enumerate(probs)},
    }


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ravdess", type=str, default=None, help="Путь к папке RAVDESS")
    parser.add_argument("--cremad",  type=str, default=None, help="Путь к папке CREMA-D")
    parser.add_argument("--predict", type=str, default=None, help="Путь к .wav для инференса")
    args = parser.parse_args()

    if args.predict:
        # Инференс на готовой модели
        processor = Wav2Vec2Processor.from_pretrained(CONFIG["model_name"])
        model = EmotionClassifier(NUM_CLASSES).to(CONFIG["device"])
        model.load_state_dict(torch.load(f"{CONFIG['output_dir']}/best_model.pt",
                                          map_location=CONFIG["device"]))
        result = predict(args.predict, model, processor)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        train(ravdess_dir=args.ravdess, cremad_dir=args.cremad)
