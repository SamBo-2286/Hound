#!/usr/bin/env python3
"""
HOUND Wake Word Detector — Body Service

Pipeline:
  1. Audio capture from C920 mic (PyAudio, hw:1,0)
  2. VAD (energy-based) — detect speech segments
  3. MFCC extraction (librosa, 13 coefficients)
  4. Binary classification (ONNX runtime, custom LSTM model)
  5. Trigger face unlock via WebSocket to HUD

Outputs to /opt/ollie-body/hound-wake-venv/var/detector.log
Sends trigger events to websocket://127.0.0.1:8092 (voice-bridge)
"""

import os, sys, json, time, wave, threading, logging, numpy as np, signal

try:
    import pyaudio, torch, onnxruntime, librosa, scipy.io.wavfile
except ImportError as e:
    print(f"FATAL: Missing dependency: {e}")
    sys.exit(1)

import websocket


class Config:
    sample_rate = 16000
    chunk_size = 1024
    device_index = 5

    # VAD — lowered from 0.020 to catch TV-distance speech (~0.003-0.008 RMS)
    vad_threshold = 0.003
    vad_log_every = 100

    n_mfcc = 13
    n_mels = 40
    hop_length = 512
    win_length = 2048
    n_fft = 2048

    model_path = "/opt/ollie-body/wake-word-models/hound_classifier.onnx"
    metadata_path = "/opt/ollie-body/wake-word-models/hound_metadata.json"
    default_threshold = 0.05  # Very low for TV-distance speech — raise after 50+ positive samples
    threshold_override = None

    max_frames = 80
    cooldown_seconds = 1.5

    ws_url = "ws://127.0.0.1:8092"

    log_dir = "/opt/ollie-body/hound-wake-venv/var"
    log_file = os.path.join(log_dir, "detector.log")


logger = logging.getLogger("hound-wake-word")
logger.setLevel(logging.DEBUG)

os.makedirs(Config.log_dir, exist_ok=True)
fh = logging.FileHandler(Config.log_file)
fh.setLevel(logging.DEBUG)
fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(fh)

ch = logging.StreamHandler(sys.stdout)
ch.setLevel(logging.INFO)
ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
logger.addHandler(ch)


class SileroVAD:
    def __init__(self):
        self.threshold = Config.vad_threshold

    def detect(self, audio_chunk):
        rms = np.sqrt(np.mean(audio_chunk.astype(np.float32) ** 2))
        return rms > self.threshold


class MFCCExtractor:
    def __init__(self, mean=0.0, std=1.0):
        self.mean = mean
        self.std = std
        self.n_mels = Config.n_mels
        self.hop_length = Config.hop_length
        self.win_length = Config.win_length
        self.n_fft = Config.n_fft

    def extract(self, audio):
        mel = librosa.feature.melspectrogram(
            y=audio, sr=Config.sample_rate,
            n_mels=self.n_mels, hop_length=self.hop_length,
            win_length=self.win_length, n_fft=self.n_fft
        )
        mel = librosa.power_to_db(mel, ref=np.max)

        mfcc = librosa.feature.mfcc(
            y=audio, sr=Config.sample_rate,
            n_mfcc=Config.n_mfcc, hop_length=self.hop_length,
            win_length=self.win_length, n_fft=self.n_fft
        )
        mfcc = mfcc.T

        if len(mfcc) > Config.max_frames:
            mfcc = mfcc[:Config.max_frames]
        else:
            pad = Config.max_frames - len(mfcc)
            mfcc = np.pad(mfcc, ((0, pad), (0, 0)), mode="constant")

        mfcc = (mfcc - self.mean) / self.std
        return mfcc


class WakeWordClassifier:
    def __init__(self):
        if not os.path.exists(Config.model_path):
            raise FileNotFoundError(f"Model not found at {Config.model_path}")
        if not os.path.exists(Config.metadata_path):
            raise FileNotFoundError(f"Metadata not found at {Config.metadata_path}")

        self.session = onnxruntime.InferenceSession(
            Config.model_path, providers=["CPUExecutionProvider"]
        )

        with open(Config.metadata_path) as f:
            self.metadata = json.load(f)

        norm = self.metadata["normalization"]
        self.mean = norm["mean"]
        self.std = norm["std"]
        self.threshold = Config.threshold_override or self.metadata.get("threshold", Config.default_threshold)

        arch = self.metadata["architecture"]
        logger.info(
            f"Loaded classifier: LSTM({arch['lstm_layers']}L, {arch['lstm_hidden']}h) -> binary"
        )
        logger.info(f"  Threshold: {self.threshold:.3f}")
        logger.info(f"  Normalization: mean={self.mean:.6f}, std={self.std:.6f}")

    def predict(self, mfcc_features):
        x = np.expand_dims(mfcc_features, axis=0).astype(np.float32)
        input_name = self.session.get_inputs()[0].name
        output_name = self.session.get_outputs()[0].name

        logits = self.session.run(
            [output_name], {input_name: x}
        )[0][0]

        prob = 1.0 / (1.0 + np.exp(-logits))
        triggered = prob > self.threshold
        return float(prob), triggered


class WakeWordDetector:
    def __init__(self):
        logger.info("=" * 60)
        logger.info("HOUND Wake Word Detector Starting")
        logger.info("=" * 60)

        try:
            self.classifier = WakeWordClassifier()
        except FileNotFoundError as e:
            logger.error(f"Model not found: {e}")
            sys.exit(1)

        self.vad = SileroVAD()
        logger.info(f"VAD loaded (threshold={Config.vad_threshold:.3f})")

        self.extractor = MFCCExtractor(
            mean=self.classifier.mean,
            std=self.classifier.std
        )

        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=Config.sample_rate,
            input=True,
            input_device_index=Config.device_index,
            frames_per_buffer=Config.chunk_size
        )
        logger.info(f"Audio capture: device {Config.device_index}, rate {Config.sample_rate}")

        self.last_trigger_time = 0
        self.cooldown = Config.cooldown_seconds
        self.running = True

        self.speech_buffer = []
        self.window_ms = 2000
        self.classify_every_ms = 500
        self.last_classify_time = 0
        self.vad_sample_count = 0

        self.bridge_ws = None
        self._connect_bridge()

        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

        logger.info("Detector loop started")

        try:
            import subprocess
            subprocess.run(["amixer", "-c", "1", "sset", "Mic", "15"],
                          capture_output=True, timeout=2)
            logger.info("Mic gain set to 100%")
        except Exception as e:
            logger.warning(f"Could not set mic gain: {e}")

    def _handle_signal(self, signum, frame):
        logger.info(f"Received signal {signum}, stopping...")
        self.running = False

    def _connect_bridge(self):
        try:
            self.bridge_ws = websocket.WebSocketApp(
                "ws://127.0.0.1:8092",
                on_open=self._on_bridge_connected,
                on_error=self._on_bridge_error,
                on_close=self._on_bridge_closed
            )
            self.bridge_thread = threading.Thread(target=self.bridge_ws.run_forever, daemon=True)
            self.bridge_thread.start()
            time.sleep(0.5)
            if self.bridge_ws:
                self.bridge_ws.send(json.dumps({"type": "registerHud"}))
                logger.info("Bridge connection established, registered as HUD client")
        except Exception as e:
            logger.error(f"Failed to connect to bridge: {e}")

    def _on_bridge_connected(self, ws):
        logger.info("WebSocket connected to voice-bridge")

    def _on_bridge_error(self, ws, error):
        logger.error(f"Bridge WebSocket error: {error}")

    def _on_bridge_closed(self, ws, close_status_code, close_msg):
        logger.warning("Bridge WebSocket closed -- attempting reconnect")
        try:
            self._connect_bridge()
        except Exception as e:
            logger.error(f"Reconnect failed: {e}")

    def trigger_unlock(self):
        try:
            if self.bridge_ws:
                self.bridge_ws.send(json.dumps({"type": "wakeWord"}))
                logger.info("Trigger sent to voice-bridge")
            else:
                logger.error("Bridge not connected, cannot send trigger")
        except Exception as e:
            logger.error(f"Failed to send trigger: {e}")
            try:
                self.bridge_ws.close()
            except Exception:
                pass
            self.bridge_ws = None
            try:
                self._connect_bridge()
            except Exception as reconnect_err:
                logger.error(f"Reconnect after failed trigger: {reconnect_err}")

    def process_chunk(self, audio_bytes):
        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        rms = np.sqrt(np.mean(audio.astype(np.float32) ** 2))

        # Log RMS levels periodically for debugging VAD behavior
        self.vad_sample_count += 1
        if self.vad_sample_count % Config.vad_log_every == 0:
            level = "ABOVE" if rms > self.vad.threshold else "below"
            logger.debug(f"VAD rms={rms:.5f} threshold={self.vad.threshold:.3f} {level}")

        if rms < self.vad.threshold:
            self.speech_buffer = []
            return

        self.speech_buffer.append(audio)

        buffer_ms = len(self.speech_buffer) * Config.chunk_size / Config.sample_rate * 1000

        max_chunks = int(self.window_ms / (Config.chunk_size / Config.sample_rate * 1000))
        if len(self.speech_buffer) > max_chunks:
            self.speech_buffer = self.speech_buffer[-max_chunks:]
            buffer_ms = len(self.speech_buffer) * Config.chunk_size / Config.sample_rate * 1000

        if buffer_ms < 500:
            return

        now_ms = time.time() * 1000
        if now_ms - self.last_classify_time < self.classify_every_ms:
            return
        self.last_classify_time = now_ms

        speech_audio = np.concatenate(self.speech_buffer)

        mfcc = self.extractor.extract(speech_audio)
        prob, triggered = self.classifier.predict(mfcc)
        trigger_label = "TRIGGER" if triggered else ""
        logger.debug(f"classify: prob={prob:.4f} threshold={self.classifier.threshold:.4f} buf_ms={buffer_ms:.0f} {trigger_label}")

        now = time.time()

        if triggered and (now - self.last_trigger_time) > self.cooldown:
            self.last_trigger_time = now
            logger.info(
                f"WAKE WORD TRIGGERED: prob={prob:.3f} threshold={self.classifier.threshold:.3f}"
            )
            self.trigger_unlock()

            event = {
                "type": "wake_word_trigger",
                "timestamp": now,
                "probability": prob,
                "threshold": self.classifier.threshold
            }
            with open(os.path.join(Config.log_dir, "trigger_events.jsonl"), "a") as f:
                f.write(json.dumps(event) + "\n")

            self.speech_buffer = []
            self.last_classify_time = 0


def main():
    detector = WakeWordDetector()

    loop_count = 0
    try:
        while detector.running:
            try:
                audio_bytes = detector.stream.read(Config.chunk_size, exception_on_overflow=False)
                detector.process_chunk(audio_bytes)
                loop_count += 1
                if loop_count % 500 == 0:
                    logger.info(f"Loop alive: processed {loop_count} chunks")
            except OSError as e:
                logger.error(f"Audio read error: {e}")
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Process error: {e}")
                time.sleep(0.1)

    finally:
        if detector.bridge_ws:
            try:
                detector.bridge_ws.close()
            except Exception:
                pass
        detector.stream.stop_stream()
        detector.stream.close()
        detector.p.terminate()
        logger.info("Detector stopped")


if __name__ == "__main__":
    main()
