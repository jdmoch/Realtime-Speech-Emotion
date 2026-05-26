import os
import glob
import pickle
import numpy as np
import librosa
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'ravdess')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'emotion_model.h5')
ENCODER_PATH = os.path.join(os.path.dirname(__file__), 'label_encoder.pkl')

SAMPLE_RATE = 22050
DURATION = 3
N_MFCC = 40
HOP_LENGTH = 512
# liczba ramek dla 3s audio: 1 + floor(3*22050/512) = 130
N_FRAMES = 1 + int(SAMPLE_RATE * DURATION / HOP_LENGTH)


def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)

    target_len = SAMPLE_RATE * DURATION
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]

    mfcc   = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    zcr    = librosa.feature.zero_crossing_rate(audio, hop_length=HOP_LENGTH)
    rms    = librosa.feature.rms(y=audio, hop_length=HOP_LENGTH)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr, hop_length=HOP_LENGTH)

    # każda kolumna = jedna ramka czasowa → transponujemy do (n_frames, n_features)
    seq = np.vstack([mfcc, zcr, rms, chroma]).T  # (n_frames, 54)
    seq = seq[:N_FRAMES]
    if seq.shape[0] < N_FRAMES:
        pad = np.zeros((N_FRAMES - seq.shape[0], seq.shape[1]))
        seq = np.vstack([seq, pad])
    return seq


def load_dataset():
    files = glob.glob(os.path.join(DATA_DIR, 'Actor_*', '*.wav'))
    print(f"Znaleziono {len(files)} plików audio.")

    X, y = [], []
    for i, path in enumerate(files):
        if i % 100 == 0:
            print(f"  Przetwarzam {i}/{len(files)}...")
        try:
            emotion_code = os.path.basename(path).split('-')[2]
            features = extract_features(path)
            X.append(features)
            y.append(emotion_code)
        except Exception as e:
            print(f"  Błąd dla {path}: {e}")

    return np.array(X), np.array(y)


def build_model(n_frames, n_features, num_classes):
    model = Sequential([
        LSTM(128, input_shape=(n_frames, n_features), return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax'),
    ])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


def main():
    print("=== Ładowanie datasetu ===")
    X, y = load_dataset()
    print(f"Shape X: {X.shape}, unikalne emocje: {np.unique(y)}")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    y_cat = to_categorical(y_enc)

    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(le, f)
    print(f"LabelEncoder zapisany: {ENCODER_PATH}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_enc
    )

    classes = np.unique(y_enc)
    weights = compute_class_weight('balanced', classes=classes, y=y_enc)
    class_weight = dict(zip(classes, weights))

    print("\n=== Trening modelu ===")
    n_frames, n_features = X_train.shape[1], X_train.shape[2]
    model = build_model(n_frames, n_features, y_cat.shape[1])
    model.summary()

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(MODEL_PATH, save_best_only=True, verbose=1),
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=32,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    _, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n=== Wyniki na zbiorze testowym ===")
    print(f"Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"Model zapisany: {MODEL_PATH}")


if __name__ == '__main__':
    main()
