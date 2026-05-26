# Speech Emotion Detection

A real-time web application for recognizing emotions from speech. It captures audio from a microphone and classifies it into 8 emotions using an LSTM model trained on the RAVDESS dataset.

## Demo

**Happy (83% confidence)**
![App - Happy emotion detected](screenshots/a.png)

**Calm (67% confidence) — emotion history over 30 seconds**
![App - Calm emotion with history](screenshots/b.png)

**Surprised (92% confidence)**
![App - Surprised emotion detected](screenshots/c.png)

## Emotions

| Code | Emotion |
|------|---------|
| neutral | Neutral |
| calm | Calm |
| happy | Happy |
| sad | Sad |
| angry | Angry |
| fearful | Fearful |
| disgust | Disgust |
| surprised | Surprised |

## Model Architecture

- Audio features: MFCC (40), ZCR, RMS, Chroma STFT — 54 features per time frame
- Model: LSTM (128) → Dropout → LSTM (64) → Dropout → Dense (64) → Softmax
- Input: 3-second audio window (130 frames × 54 features)
- Dataset: [RAVDESS](https://zenodo.org/record/1188976) — 24 actors, ~1440 recordings

## Results

The model achieved ~57–58% accuracy on the validation set (8 classes, random baseline: 12.5%).

## Requirements

- Python 3.10
- Microphone

## Installation

```bash
pip install -r requirements.txt
```

> On Windows, PortAudio may need to be installed before `pyaudio`:
> `pip install pipwin && pipwin install pyaudio`

## Running the App

### Pre-trained model (no training needed)

The file `model/emotion_model.h5` is already included. Just run the app:

```bash
streamlit run app.py
```

### Training from scratch

1. Download the RAVDESS dataset: https://zenodo.org/record/1188976 (Audio_Speech_Actors_01-24.zip)
2. Extract it to `data/ravdess/` with the following structure:
   ```
   data/ravdess/Actor_01/*.wav
   data/ravdess/Actor_02/*.wav
   ...
   ```
3. Run training:
   ```bash
   python model/train.py
   ```

## Project Structure

```
├── app.py                  # Streamlit application
├── audio_stream.py         # microphone audio capture
├── feature_extractor.py    # feature extraction (MFCC, ZCR, RMS, Chroma)
├── requirements.txt
├── model/
│   ├── train.py            # training script
│   ├── emotion_model.h5    # trained model
│   ├── label_encoder.pkl   # label encoder
│   └── training_history.json
└── data_sample/            # sample recordings for testing (from RAVDESS)
```
