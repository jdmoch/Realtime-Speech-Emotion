import pickle
from collections import deque

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import librosa
import librosa.display
import matplotlib.pyplot as plt
from streamlit_autorefresh import st_autorefresh
from tensorflow.keras.models import load_model

from audio_stream import AudioStream
from feature_extractor import extract_features, SAMPLE_RATE

MODEL_PATH = 'model/emotion_model.h5'
ENCODER_PATH = 'model/label_encoder.pkl'

EMOTIONS = {
    '01': ('neutral',   'Neutralna',   '#9E9E9E'),
    '02': ('calm',      'Spokój',      '#42A5F5'),
    '03': ('happy',     'Radość',      '#FFCA28'),
    '04': ('sad',       'Smutek',      '#5C6BC0'),
    '05': ('angry',     'Złość',       '#EF5350'),
    '06': ('fearful',   'Strach',      '#AB47BC'),
    '07': ('disgust',   'Wstręt',      '#66BB6A'),
    '08': ('surprised', 'Zaskoczenie', '#FF7043'),
}

HISTORY_LEN = 30
SMOOTH_WINDOW = 5


@st.cache_resource
def load_resources():
    model = load_model(MODEL_PATH)
    with open(ENCODER_PATH, 'rb') as f:
        le = pickle.load(f)
    return model, le


def predict(model, le, audio):
    features = extract_features(audio, SAMPLE_RATE)
    x = features.reshape(1, features.shape[0], features.shape[1])
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    label = le.inverse_transform([idx])[0]
    return label, float(probs[idx]), probs


def smooth_prediction(recent):
    if not recent:
        return None, 0.0, None
    labels = [r[0] for r in recent]
    best = max(set(labels), key=labels.count)
    avg_conf = np.mean([r[1] for r in recent if r[0] == best])
    avg_probs = np.mean([r[2] for r in recent], axis=0)
    return best, float(avg_conf), avg_probs


def build_probs_chart(probs, le, highlight_code):
    codes = le.classes_
    names = [EMOTIONS.get(c, (c, c, '#888'))[1] for c in codes]
    colors = [
        EMOTIONS.get(c, (c, c, '#888'))[2] if c == highlight_code else '#2a2a3a'
        for c in codes
    ]
    fig = go.Figure(go.Bar(
        x=list(probs),
        y=names,
        orientation='h',
        marker_color=colors,
        text=[f'{p:.0%}' for p in probs],
        textposition='outside',
        cliponaxis=False,
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=60, t=10, b=10),
        xaxis=dict(range=[0, 1.15], showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(autorange='reversed'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#ccc', size=13),
    )
    return fig


def build_empty_probs_chart(le):
    names = [EMOTIONS.get(c, (c, c, '#888'))[1] for c in le.classes_]
    fig = go.Figure(go.Bar(
        x=[0] * len(names),
        y=names,
        orientation='h',
        marker_color='#2a2a3a',
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=60, t=10, b=10),
        xaxis=dict(range=[0, 1.15], showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(autorange='reversed'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#ccc', size=13),
    )
    return fig


def build_history_chart(history):
    if not history:
        fig = go.Figure()
        fig.update_layout(
            height=230,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
        )
        return fig

    times = list(range(len(history)))
    pol_names = [EMOTIONS.get(h['code'], (h['code'],) * 3)[1] for h in history]
    colors_list = [EMOTIONS.get(h['code'], (h['code'],) * 3)[2] for h in history]
    confs = [h['confidence'] for h in history]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times,
        y=pol_names,
        mode='lines+markers',
        marker=dict(size=8, color=colors_list),
        line=dict(color='rgba(150,150,200,0.3)', width=2),
        hovertemplate='%{y}<br>Pewnosc: %{text}<extra></extra>',
        text=[f'{c:.0%}' for c in confs],
    ))
    fig.update_layout(
        height=230,
        margin=dict(l=10, r=10, t=10, b=30),
        xaxis=dict(title='Sekundy temu', showgrid=False, color='#888'),
        yaxis=dict(showgrid=True, gridcolor='#222', color='#ccc'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#ccc'),
    )
    return fig


def build_spectrogram(audio):
    fig, ax = plt.subplots(figsize=(7, 2), facecolor='none')
    S = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_mels=64)
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_db, sr=SAMPLE_RATE, x_axis='time', y_axis='mel',
                             ax=ax, cmap='magma')
    ax.set(title='', xlabel='Czas [s]', ylabel='Mel')
    ax.tick_params(colors='#888')
    plt.tight_layout(pad=0.2)
    return fig


def main():
    st.set_page_config(page_title='Detekcja emocji', layout='wide')

    try:
        model, le = load_resources()
    except Exception as e:
        st.error(f'Nie mozna zaladowac modelu: {e}. Uruchom najpierw: python model/train.py')
        return

    if 'stream' not in st.session_state:
        st.session_state.stream = AudioStream()
    if 'running' not in st.session_state:
        st.session_state.running = False
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'recent' not in st.session_state:
        st.session_state.recent = deque(maxlen=SMOOTH_WINDOW)

    stream = st.session_state.stream

    if st.session_state.running:
        st_autorefresh(interval=1000, key='autorefresh')

    hdr_col, btn_col = st.columns([5, 1])
    hdr_col.title('Detekcja emocji w mowie')
    with btn_col:
        st.write('')
        st.write('')
        if not st.session_state.running:
            if st.button('Start', use_container_width=True):
                stream.start()
                st.session_state.running = True
                st.rerun()
        else:
            if st.button('Stop', use_container_width=True):
                stream.stop()
                st.session_state.running = False
                st.rerun()

    left, right = st.columns([1, 1])

    with left:
        st.subheader('Aktualna emocja')
        emotion_placeholder = st.empty()
        st.subheader('Rozklad prawdopodobienstw')
        probs_placeholder = st.empty()

    with right:
        st.subheader('Historia emocji')
        history_placeholder = st.empty()
        st.subheader('Spektrogram')
        spec_placeholder = st.empty()

    if not st.session_state.running:
        emotion_placeholder.info('Nacisnij Start aby rozpoczac nasluchiwanie.')
        probs_placeholder.plotly_chart(
            build_empty_probs_chart(le), use_container_width=True, key='probs_idle'
        )
        history_placeholder.plotly_chart(
            build_history_chart(st.session_state.history),
            use_container_width=True, key='history_idle'
        )
        return

    audio = stream.get_latest_window()

    if stream.is_silent(audio):
        emotion_placeholder.warning('Cisza - brak sygnalu audio.')
        probs_placeholder.plotly_chart(
            build_empty_probs_chart(le), use_container_width=True, key='probs_silence'
        )
    else:
        try:
            raw_label, raw_conf, probs = predict(model, le, audio)
            st.session_state.recent.append((raw_label, raw_conf, probs))
            label, confidence, avg_probs = smooth_prediction(st.session_state.recent)

            _, pol_name, color = EMOTIONS.get(label, (label, label, '#555'))

            emotion_placeholder.markdown(
                f'<div style="border-left: 6px solid {color}; padding: 16px 20px; '
                f'background: {color}18; border-radius: 4px; margin-bottom: 8px;">'
                f'<span style="font-size:32px; font-weight:700; color:{color};">{pol_name}</span><br>'
                f'<span style="color:#aaa; font-size:14px;">Pewnosc: {confidence:.0%}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            probs_placeholder.plotly_chart(
                build_probs_chart(avg_probs, le, label),
                use_container_width=True,
                key=f'probs_{len(st.session_state.history)}',
            )

            st.session_state.history.append({'code': label, 'confidence': confidence})
            if len(st.session_state.history) > HISTORY_LEN:
                st.session_state.history.pop(0)

        except Exception as e:
            emotion_placeholder.warning(f'Blad predykcji: {e}')
            probs_placeholder.plotly_chart(
                build_empty_probs_chart(le), use_container_width=True, key='probs_err'
            )

    history_placeholder.plotly_chart(
        build_history_chart(st.session_state.history),
        use_container_width=True,
        key=f'history_{len(st.session_state.history)}',
    )

    try:
        spec_placeholder.pyplot(build_spectrogram(audio))
        plt.close('all')
    except Exception:
        pass


if __name__ == '__main__':
    main()
