"""Dinle V2 - düşük gecikmeli canlı dikte oturumu."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import queue
import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd

from dinle.config import (
    CHANNELS,
    DEVICE,
    LIVE_COMPUTE_TYPE,
    LIVE_DICTATION_LANGUAGE,
    LIVE_FRAME_MS,
    LIVE_MAX_CHUNK_SECONDS,
    LIVE_MIN_SPEECH_SECONDS,
    LIVE_PREROLL_SECONDS,
    LIVE_QUEUE_MAXSIZE,
    LIVE_SILENCE_THRESHOLD,
    LIVE_TRAILING_SILENCE_SECONDS,
    SAMPLE_RATE,
    _state,
)
from dinle.models import get_whisper_model

logger = logging.getLogger(__name__)


@dataclass
class _FramePacket:
    audio: np.ndarray
    duration: float
    is_speech: bool


def _resample_audio(audio: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Ses verisini hafif maliyetli lineer enterpolasyonla yeniden örnekle."""
    if from_rate == to_rate or len(audio) == 0:
        return audio.astype(np.float32, copy=False)

    duration = len(audio) / float(from_rate)
    target_length = max(1, int(round(duration * to_rate)))
    src_positions = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    dst_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    resampled = np.interp(dst_positions, src_positions, audio)
    return resampled.astype(np.float32, copy=False)


def list_input_devices() -> list[dict]:
    """Sistemdeki kullanılabilir giriş cihazlarını döndür."""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    results = []

    for index, device in enumerate(devices):
        if device["max_input_channels"] <= 0:
            continue

        hostapi_index = int(device.get("hostapi", -1))
        hostapi_name = ""
        if 0 <= hostapi_index < len(hostapis):
            hostapi_name = str(hostapis[hostapi_index].get("name", ""))

        results.append(
            {
                "id": index,
                "name": str(device["name"]),
                "max_input_channels": int(device["max_input_channels"]),
                "default_samplerate": int(float(device["default_samplerate"])),
                "hostapi_name": hostapi_name,
            }
        )

    return results


def _get_default_input_device_index() -> int | None:
    """sounddevice varsayılan giriş cihazı indeksini çöz."""
    default_device = sd.default.device

    if isinstance(default_device, (list, tuple)):
        if not default_device:
            return None
        candidate = default_device[0]
    else:
        candidate = default_device

    if candidate in (None, -1):
        return None

    try:
        return int(candidate)
    except (TypeError, ValueError):
        return None


def _find_input_device(device_id: int | None) -> dict | None:
    if device_id is None:
        return None

    for device in list_input_devices():
        if device["id"] == device_id:
            return device

    return None


def format_input_device_label(device: dict) -> str:
    """Cihazı kullanıcıya uygun tek satıra çevir."""
    hostapi_name = device.get("hostapi_name") or "hostapi?"
    return (
        f"[{device['id']}] {device['name']} "
        f"({device['max_input_channels']} ch, {hostapi_name})"
    )


def get_selected_input_device_index() -> int | None:
    """Seçili mikrofon indeksini döndür."""
    return _state.selected_input_device


def get_selected_input_device_label() -> str:
    """Seçili veya varsayılan mikrofona ait gösterim metni üret."""
    selected = get_selected_input_device_index()
    if selected is None:
        default_device = _find_input_device(_get_default_input_device_index())
        if default_device:
            return f"Sistem varsayılanı: {format_input_device_label(default_device)}"
        return "Sistem varsayılanı"

    device = _find_input_device(selected)
    if device:
        return format_input_device_label(device)

    return f"Bilinmeyen mikrofon #{selected}"


def set_selected_input_device(device_id: int | None):
    """Canlı dikte için kullanılacak mikrofona karar ver."""
    if device_id is not None and _find_input_device(device_id) is None:
        raise ValueError(f"Giriş cihazı bulunamadı: {device_id}")

    _state.selected_input_device = device_id
    logger.info("Seçili mikrofon güncellendi: %s", get_selected_input_device_label())


def resolve_input_device_for_stream() -> int | None:
    """InputStream'e verilecek cihaz indeksini belirle."""
    selected = get_selected_input_device_index()
    if selected is None:
        return None

    if _find_input_device(selected) is None:
        logger.warning(
            "Seçili mikrofon artık görünmüyor, sistem varsayılanına dönülüyor: %s",
            selected,
        )
        _state.selected_input_device = None
        return None

    return selected


class SpeechChunker:
    """Kısa sessizliklere göre konuşmayı küçük parçalara böler."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        silence_threshold: float = LIVE_SILENCE_THRESHOLD,
        min_speech_seconds: float = LIVE_MIN_SPEECH_SECONDS,
        max_chunk_seconds: float = LIVE_MAX_CHUNK_SECONDS,
        trailing_silence_seconds: float = LIVE_TRAILING_SILENCE_SECONDS,
        preroll_seconds: float = LIVE_PREROLL_SECONDS,
    ):
        self.sample_rate = sample_rate
        self.silence_threshold = silence_threshold
        self.min_speech_seconds = min_speech_seconds
        self.max_chunk_seconds = max_chunk_seconds
        self.trailing_silence_seconds = trailing_silence_seconds
        self.preroll_seconds = preroll_seconds
        self._preroll: deque[_FramePacket] = deque()
        self._preroll_seconds = 0.0
        self._frames: list[np.ndarray] = []
        self._chunk_seconds = 0.0
        self._speech_seconds = 0.0
        self._silence_seconds = 0.0
        self._active = False

    def add_audio(self, audio: np.ndarray) -> np.ndarray | None:
        frame = np.asarray(audio, dtype=np.float32).reshape(-1)
        duration = len(frame) / self.sample_rate
        rms = float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0
        is_speech = rms >= self.silence_threshold
        packet = _FramePacket(audio=frame, duration=duration, is_speech=is_speech)

        if not self._active and not is_speech:
            self._push_preroll(packet)
            return None

        if is_speech and not self._active:
            self._active = True
            self._frames.extend(item.audio for item in self._preroll)
            self._chunk_seconds += self._preroll_seconds
            self._preroll.clear()
            self._preroll_seconds = 0.0

        if self._active:
            self._frames.append(packet.audio)
            self._chunk_seconds += packet.duration
            if is_speech:
                self._speech_seconds += packet.duration
                self._silence_seconds = 0.0
            else:
                self._silence_seconds += packet.duration

            if (
                self._speech_seconds >= self.max_chunk_seconds
                or self._silence_seconds >= self.trailing_silence_seconds
            ):
                return self.flush()

        return None

    def flush(self, force: bool = False) -> np.ndarray | None:
        if not self._frames:
            return None

        if not force and self._speech_seconds < self.min_speech_seconds:
            self._reset()
            return None

        audio = np.concatenate(self._frames).astype(np.float32, copy=False)
        self._reset()
        return audio

    def _push_preroll(self, packet: _FramePacket):
        self._preroll.append(packet)
        self._preroll_seconds += packet.duration

        while self._preroll and self._preroll_seconds > self.preroll_seconds:
            removed = self._preroll.popleft()
            self._preroll_seconds -= removed.duration

    def _reset(self):
        self._frames = []
        self._chunk_seconds = 0.0
        self._speech_seconds = 0.0
        self._silence_seconds = 0.0
        self._active = False


class LiveDictationSession:
    """Mikrofondan sürekli dinleyip kısa parçaları doğrudan yazdırır."""

    def __init__(self, text_sink: Callable[[str], None]):
        self._text_sink = text_sink
        self._audio_queue: queue.Queue[np.ndarray | None] = queue.Queue(
            maxsize=LIVE_QUEUE_MAXSIZE
        )
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._stream: sd.InputStream | None = None
        self._running = False
        self._dropped_frames = 0
        self._input_sample_rate = SAMPLE_RATE
        self._last_level_log_at = 0.0
        self._speech_detected = False

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self):
        if self._running:
            logger.info("Canlı dikte zaten aktif")
            return

        self._running = True  # race condition'ı erken engelle
        self._audio_queue = queue.Queue(maxsize=LIVE_QUEUE_MAXSIZE)
        self._stop_event = threading.Event()
        self._dropped_frames = 0
        self._last_level_log_at = 0.0
        self._speech_detected = False
        self._worker_thread = threading.Thread(
            target=self._worker_loop_guarded,
            name="dinle-live-worker",
            daemon=True,
        )
        self._worker_thread.start()

        try:
            stream_device = resolve_input_device_for_stream()
            device_info = sd.query_devices(device=stream_device, kind="input")
            self._input_sample_rate = int(float(device_info["default_samplerate"]))
            stream_channels = max(1, min(CHANNELS, int(device_info["max_input_channels"])))
            blocksize = max(1, int(self._input_sample_rate * (LIVE_FRAME_MS / 1000)))
            self._stream = sd.InputStream(
                device=stream_device,
                samplerate=self._input_sample_rate,
                channels=stream_channels,
                dtype="float32",
                blocksize=blocksize,
                callback=self._audio_callback,
            )
            self._stream.start()
            logger.info(
                "Canlı dikte başlatıldı: model=%s, cihaz=%s, dil=%s, mikrofon=%s, hz=%s",
                _state.live_dictation_model,
                DEVICE,
                LIVE_DICTATION_LANGUAGE,
                get_selected_input_device_label(),
                self._input_sample_rate,
            )
        except Exception:
            self._running = False
            self._stop_event.set()
            self._enqueue_control(None, replace_oldest=True)
            if self._stream is not None:
                self._stream.close()
                self._stream = None
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=2)
                self._worker_thread = None
            raise

    def stop(self):
        if not self._running and not self._worker_thread:
            return

        self._running = False
        self._stop_event.set()

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        self._enqueue_control(None, replace_oldest=True)

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5)
            self._worker_thread = None

        self._drain_queue()
        logger.info("Canlı dikte durduruldu")

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            logger.warning("Canlı dikte ses durumu: %s", status)

        if not self._running:
            return

        frame = indata.copy()
        if frame.ndim > 1:
            frame = frame.mean(axis=1)
        frame = frame.reshape(-1).astype(np.float32, copy=False)

        rms = float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0
        now = time.monotonic()
        if now - self._last_level_log_at >= 1.5:
            if rms < LIVE_SILENCE_THRESHOLD * 0.5:
                logger.warning(
                    "Mikrofon sesi çok düşük! rms=%.4f esik=%.4f — doğru mikrofonu seçin (tray menüsü)",
                    rms,
                    LIVE_SILENCE_THRESHOLD,
                )
            else:
                logger.info(
                    "Mikrofon seviye rms=%.4f esik=%.4f mikrofon=%s",
                    rms,
                    LIVE_SILENCE_THRESHOLD,
                    get_selected_input_device_label(),
                )
            self._last_level_log_at = now

        if rms >= LIVE_SILENCE_THRESHOLD and not self._speech_detected:
            self._speech_detected = True
            logger.info("Konuşma algılandı, transkripsiyon için parça toplanıyor")

        frame = _resample_audio(frame, self._input_sample_rate, SAMPLE_RATE)
        self._enqueue_control(frame, replace_oldest=True)

    def _worker_loop_guarded(self):
        try:
            self._worker_loop()
        except Exception as exc:
            logger.error("Canlı dikte worker çöktü: %s", exc, exc_info=True)
        finally:
            self._running = False
            logger.debug("Canlı dikte worker sonlandı")

    def _worker_loop(self):
        model = get_whisper_model(
            model_name=_state.live_dictation_model,
            device=DEVICE,
            compute_type=LIVE_COMPUTE_TYPE,
        )
        chunker = SpeechChunker()

        while not self._stop_event.is_set():
            try:
                frame = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if frame is None:
                break

            ready_chunk = chunker.add_audio(frame)
            if ready_chunk is not None:
                self._transcribe_and_emit(model, ready_chunk)

        trailing_chunk = chunker.flush(force=True)
        if trailing_chunk is not None:
            self._transcribe_and_emit(model, trailing_chunk)

    def _enqueue_control(self, item: np.ndarray | None, replace_oldest: bool):
        try:
            self._audio_queue.put_nowait(item)
            return
        except queue.Full:
            if not replace_oldest:
                raise

        try:
            self._audio_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            self._audio_queue.put_nowait(item)
            return
        except queue.Full:
            pass

        if item is not None:
            self._dropped_frames += 1
            if self._dropped_frames == 1 or self._dropped_frames % 10 == 0:
                logger.warning(
                    "Canlı dikte geride kaldı, eski ses atlandı (toplam=%d)",
                    self._dropped_frames,
                )

    def _drain_queue(self):
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def _transcribe_and_emit(self, model, audio: np.ndarray):
        if len(audio) == 0:
            return

        started_at = time.perf_counter()
        try:
            text, detected_lang = model.transcribe(
                audio,
                language=LIVE_DICTATION_LANGUAGE,
            )
        except Exception as exc:
            logger.error("Canlı dikte transkripsiyon hatası: %s", exc)
            return

        if not text:
            return

        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        logger.info(
            "Canlı dikte parçası yazılıyor (%d ms, dil=%s, %d karakter)",
            elapsed_ms,
            detected_lang,
            len(text),  # söylenen metin günlüğe yazılmaz
        )
        self._text_sink(text + " ")
