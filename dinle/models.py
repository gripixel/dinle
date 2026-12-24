"""Dinle - ASR model yönetimi ve yükleme modülü

Whisper modelleri iki backend ile çalışır:
- faster-whisper (CTranslate2): CPU ve NVIDIA CUDA (hızlı)
- transformers + torch-directml: AMD/Intel/NVIDIA GPU (DirectML)
"""

import logging
import threading

import numpy as np

from dinle.config import (
    ASRModel,
    DEVICE,
    LIVE_COMPUTE_TYPE,
    WHISPER_HF_IDS,
)

logger = logging.getLogger(__name__)

# Model örnekleri — lazy yükleme ile başlatılır
_whisper_models: dict = {}
_whisper_lock = threading.Lock()
_live_preload_thread = None


def _normalize_compute_type(device: str, compute_type: str | None) -> str:
    """Aygıta göre güvenli compute_type değeri üret."""
    value = (compute_type or "int8").strip().lower()

    if device == "cpu" and value in {"float16", "float32"}:
        logger.warning(
            "CPU için compute_type=%s verimsiz/uyumsuz olabilir; int8 kullanılacak",
            value,
        )
        return "int8"

    return value


class WhisperBackend:
    """Whisper transkripsiyon backend'i.

    faster-whisper (CTranslate2) ile CPU/CUDA,
    transformers + torch-directml ile AMD/Intel/NVIDIA GPU desteği sunar.
    """

    def __init__(self, model_name: str, device: str, compute_type: str = "int8"):
        self.model_name = model_name
        self.device = device
        self.compute_type = _normalize_compute_type(device, compute_type)
        self._model = None
        self._processor = None
        self._torch_device = None
        self._load()

    def _load(self):
        if self.device == "directml":
            self._load_directml()
        else:
            self._load_ctranslate2()

    def _load_ctranslate2(self):
        from faster_whisper import WhisperModel

        logger.info(
            "Whisper modeli yükleniyor: %s (device=%s, compute_type=%s)",
            self.model_name,
            self.device,
            self.compute_type,
        )
        try:
            self._model = WhisperModel(
                self.model_name, device=self.device, compute_type=self.compute_type
            )
        except ValueError as exc:
            # Bazı sistemlerde kullanıcı ayarı geçerli görünse bile backend reddedebilir.
            if self.device == "cpu" and self.compute_type != "int8":
                logger.warning(
                    "Model yükleme compute_type=%s ile başarısız oldu (%s). int8 fallback deneniyor.",
                    self.compute_type,
                    exc,
                )
                self.compute_type = "int8"
                self._model = WhisperModel(
                    self.model_name, device=self.device, compute_type=self.compute_type
                )
            else:
                raise
        logger.info("Whisper modeli yüklendi: %s", self.model_name)

    def _load_directml(self):
        import torch_directml
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        hf_id = WHISPER_HF_IDS.get(self.model_name, f"openai/whisper-{self.model_name}")
        self._torch_device = torch_directml.device()

        logger.info(
            "Whisper DirectML modeli yükleniyor: %s → %s (device=%s)",
            self.model_name,
            hf_id,
            self._torch_device,
        )

        self._processor = WhisperProcessor.from_pretrained(hf_id)
        self._model = WhisperForConditionalGeneration.from_pretrained(hf_id).to(
            self._torch_device
        )
        logger.info("Whisper DirectML modeli yüklendi: %s", self.model_name)

    @staticmethod
    def _load_audio_file(wav_path: str) -> np.ndarray:
        from scipy.io import wavfile

        sr, audio = wavfile.read(wav_path)
        if audio.dtype != np.float32:
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype == np.int32:
                audio = audio.astype(np.float32) / 2147483648.0
            else:
                audio = audio.astype(np.float32)

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        if sr != 16000:
            # Basit lineer enterpolasyon ile yeniden örnekle
            duration = len(audio) / float(sr)
            target_length = max(1, int(round(duration * 16000)))
            src_positions = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
            dst_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
            audio = np.interp(dst_positions, src_positions, audio)

        return audio.astype(np.float32, copy=False)

    def transcribe(self, audio_input, language: str | None = None, **kwargs):
        """Ses girişini transkribe et.

        Args:
            audio_input: WAV dosya yolu (str) veya numpy array (np.ndarray)
            language: Dil kodu (örn. "tr", "en")

        Returns:
            (text, detected_lang) tuple'ı
        """
        if isinstance(audio_input, str) and self.device == "directml":
            audio_input = self._load_audio_file(audio_input)

        if self.device == "directml":
            return self._transcribe_directml(audio_input, language)
        else:
            return self._transcribe_ctranslate2(audio_input, language, **kwargs)

    def _transcribe_ctranslate2(self, audio_input, language: str | None = None, **kwargs):
        segments, info = self._model.transcribe(
            audio_input,
            language=language,
            task="transcribe",
            beam_size=kwargs.get("beam_size", 1),
            best_of=kwargs.get("best_of", 1),
            temperature=kwargs.get("temperature", 0.0),
            condition_on_previous_text=kwargs.get("condition_on_previous_text", False),
            vad_filter=kwargs.get("vad_filter", False),
            without_timestamps=kwargs.get("without_timestamps", True),
            word_timestamps=kwargs.get("word_timestamps", False),
        )
        text = " ".join(
            segment.text.strip() for segment in segments if segment.text
        ).strip()
        detected_lang = getattr(info, "language", language)
        return text, detected_lang

    def _transcribe_directml(self, audio: np.ndarray, language: str | None = None):
        import torch

        inputs = self._processor(
            audio, sampling_rate=16000, return_tensors="pt"
        )
        input_features = inputs.input_features.to(self._torch_device)

        with torch.no_grad():
            predicted_ids = self._model.generate(
                input_features, language=language, task="transcribe"
            )

        transcription = self._processor.batch_decode(
            predicted_ids, skip_special_tokens=True
        )[0]
        return transcription.strip(), (language or "auto")

    def __del__(self):
        self._model = None
        self._processor = None
        self._torch_device = None


def get_whisper_model(
    model_name: str = None, device: str = None, compute_type: str = None
):
    """Whisper modelini döndür, gerekirse yükle.

    Returns:
        WhisperBackend nesnesi
    """
    global _whisper_models

    if model_name is None:
        from dinle.config import _state

        model_name = _state.live_dictation_model

    if device is None:
        device = DEVICE

    if compute_type is None:
        compute_type = LIVE_COMPUTE_TYPE
    compute_type = _normalize_compute_type(device, compute_type)

    key = (model_name, device, compute_type)
    with _whisper_lock:
        if key not in _whisper_models:
            _whisper_models[key] = WhisperBackend(model_name, device, compute_type)
        return _whisper_models[key]


def get_active_model():
    """Aktif ASR modelini döndür"""
    from dinle.config import _state

    return _state.active_model


def switch_model(model: ASRModel):
    """Aktif modeli değiştir

    Args:
        model: Yeni aktif model
    """
    from dinle.config import _state

    _state.active_model = model
    logger.info("Aktif model değiştirildi: %s", model.value)


def get_model_for_active():
    """Aktif modele uygun model nesnesini döndür

    Returns:
        WhisperBackend nesnesi
    """
    active = get_active_model()
    return get_whisper_model(model_name=active.value)


def warm_up_live_model_async():
    """Canlı dikte modelini arka planda önden yükle."""
    global _live_preload_thread

    if _live_preload_thread and _live_preload_thread.is_alive():
        return

    def _runner():
        try:
            from dinle.config import _state

            model_name = _state.live_dictation_model
            get_whisper_model(
                model_name=model_name, device=DEVICE, compute_type=LIVE_COMPUTE_TYPE
            )
            logger.info(
                "Canlı dikte modeli hazır: %s (device=%s)", model_name, DEVICE
            )
        except Exception as exc:
            logger.warning("Canlı dikte modeli ön yüklenemedi: %s", exc)

    _live_preload_thread = threading.Thread(
        target=_runner,
        name="dinle-live-preload",
        daemon=True,
    )
    _live_preload_thread.start()
