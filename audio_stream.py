import threading
import numpy as np
import pyaudio

SAMPLE_RATE = 22050
WINDOW_SIZE = 3
HOP_SIZE = 1
CHUNK = 1024
SILENCE_THRESHOLD = 0.01


class AudioStream:
    def __init__(self):
        self._buffer = np.zeros(SAMPLE_RATE * WINDOW_SIZE, dtype=np.float32)
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._pa = None
        self._stream = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._pa = pyaudio.PyAudio()
        self._stream = self._pa.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK,
        )
        self._thread = threading.Thread(target=self._record_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._pa:
            self._pa.terminate()
        self._stream = None
        self._pa = None

    def get_latest_window(self):
        with self._lock:
            return self._buffer.copy()

    def is_silent(self, audio: np.ndarray) -> bool:
        return float(np.sqrt(np.mean(audio ** 2))) < SILENCE_THRESHOLD

    def _record_loop(self):
        samples_per_hop = SAMPLE_RATE * HOP_SIZE
        while self._running:
            try:
                raw = self._stream.read(samples_per_hop, exception_on_overflow=False)
                chunk = np.frombuffer(raw, dtype=np.float32)
                with self._lock:
                    # przesuń bufor o HOP_SIZE w lewo i dopisz nowe próbki na końcu
                    self._buffer = np.roll(self._buffer, -len(chunk))
                    self._buffer[-len(chunk):] = chunk
            except Exception:
                break
