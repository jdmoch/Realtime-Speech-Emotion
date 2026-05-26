import numpy as np
import librosa

SAMPLE_RATE = 22050
DURATION = 3
N_MFCC = 40
HOP_LENGTH = 512
N_FRAMES = 1 + int(SAMPLE_RATE * DURATION / HOP_LENGTH)


def extract_features(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    target_len = sr * DURATION
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]

    mfcc   = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    zcr    = librosa.feature.zero_crossing_rate(audio, hop_length=HOP_LENGTH)
    rms    = librosa.feature.rms(y=audio, hop_length=HOP_LENGTH)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr, hop_length=HOP_LENGTH)

    seq = np.vstack([mfcc, zcr, rms, chroma]).T  # (n_frames, 54)
    seq = seq[:N_FRAMES]
    if seq.shape[0] < N_FRAMES:
        pad = np.zeros((N_FRAMES - seq.shape[0], seq.shape[1]))
        seq = np.vstack([seq, pad])
    return seq
