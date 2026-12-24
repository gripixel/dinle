"""Dinle - Yapılandırma sabitleri ve ortam değişkenleri"""

import logging
import os
import sys
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_FILE = BASE_DIR / "dinle.log"

# .env dosyasını proje kökünden yükle
load_dotenv(BASE_DIR / ".env")


def _get_optional_int(value: str | None) -> int | None:
    """Boş veya geçersiz değerleri None'a çevir."""
    if value is None:
        return None

    value = value.strip()
    if not value:
        return None

    try:
        return int(value)
    except ValueError:
        return None

# MiniMax API yapılandırması
MINIMAX_API_KEY = os.getenv("MINIMAX_API_KEY", "")
MINIMAX_BASE_URL = os.getenv("MINIMAX_BASE_URL", "https://open.minimax.chat/v1")
MINIMAX_MODEL = "MiniMax-M2.5"

# Klavye kısayolu (toggle modu: bas-başlat, tekrar bas-durdur)
HOTKEY = "<ctrl>+<shift>+d"

# Ses kayıt parametreleri
SAMPLE_RATE = 16000
CHANNELS = 1
MIN_RECORDING_DURATION = 0.5  # saniye - çok kısa kayıtları yoksay

# Cihaz seçimi: cpu, cuda, directml
DEVICE = os.getenv("DINLE_DEVICE", "cpu")

# Canlı dikte (V2) ayarları
LIVE_DICTATION_MODEL = os.getenv("DINLE_LIVE_MODEL", "large-v3-turbo")
LIVE_DICTATION_LANGUAGE: str | None = os.getenv("DINLE_LIVE_LANGUAGE", "tr") or None

# Kullanılabilir canlı dikte modelleri (tray menüsü için)
LIVE_MODEL_OPTIONS: list[tuple[str, str]] = [
    ("tiny",            "Whisper tiny  (CPU/DirectML · hızlı)"),
    ("base",            "Whisper base  (CPU/DirectML)"),
    ("small",           "Whisper small (CPU/DirectML)"),
    ("medium",          "Whisper medium (CPU/DirectML)"),
    ("large-v3",        "Whisper large-v3 (CPU/DirectML · en iyi kalite)"),
    ("large-v3-turbo",  "Whisper large-v3-turbo (CPU/DirectML · varsayılan)"),
]

# Whisper model adları → HuggingFace ID (DirectML/transformers için)
WHISPER_HF_IDS = {
    "tiny": "openai/whisper-tiny",
    "base": "openai/whisper-base",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
    "large-v3": "openai/whisper-large-v3",
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
}

# Sistem tepsisi
APP_NAME = "Dinle"

# ASR model seçenekleri
class ASRModel(str, Enum):
    WHISPER_TINY = "tiny"
    WHISPER_BASE = "base"
    WHISPER_SMALL = "small"
    WHISPER_MEDIUM = "medium"
    WHISPER_LARGE_V3 = "large-v3"
    WHISPER_LARGE_V3_TURBO = "large-v3-turbo"

# Varsayılan aktif model
ACTIVE_MODEL = ASRModel.WHISPER_LARGE_V3_TURBO

# Düzeltme etkin mi
CORRECTION_ENABLED = True

# MiniMax API zaman aşımı (saniye)
MINIMAX_TIMEOUT = 30
MINIMAX_MAX_RETRIES = 3

# MiniMax sistem promptu
SYSTEM_PROMPT = (
    "Sen profesyonel bir Türkçe transkripsiyon düzeltme asistanısın. "
    "Kullanıcı sana bir ses transkripsiyon metni verecek. Görevin şu kurallara göre metni düzeltmek:\n\n"
    "1. **Yazım ve noktalama hatalarını düzelt**: Konuşma tanıma yazılımlarının yaptığı yaygın hataları gider. "
    "Özellikle Türkçe'de sık karıştırılan harfleri (b/p, d/t, k/g, ş/s, ç/c) ve ses benzerliğinden kaynaklı yanlış kelimeleri düzelt.\n"
    "2. **Bağlamla uyumlu kelime seçimi**: Transkripsiyondaki anlamsız veya yanlış kelimeleri, cümlenin bağlamına göre en uygun Türkçe kelimeyle değiştir.\n"
    "3. **Noktalama işaretlerini ekle**: Cümle sonlarına nokta, soru cümlelerine soru işareti, bağlaçlardan sonra virgül gibi uygun noktalama işaretlerini koy.\n"
    "4. **Büyük/küçük harf kurallarını uygula**: Cümle başlarını ve özel isimleri büyük harfle yaz.\n"
    "5. **Orijinal anlamı koru**: Düzeltme yaparken kullanıcının söylemek istediği anlamı asla değiştirme. "
    "Sadece teknik hataları düzelt, içerik veya anlam üzerine yorum ekleme.\n"
    "6. **Yalnızca düzeltilmiş metni döndür**: Açıklama, yorum veya ek bilgi ekleme. "
    "Sadece düzeltilmiş metni ver.\n\n"
    "Önemli: Transkripsiyon zaten bazı İngilizce kelime ve terimler içerebilir. "
    "Bu tür kelimeleri olduğu gibi koru, Türkçeye çevirmeye çalışma. "
    "Teknik terimler, marka isimleri ve yabancı kelime ödünçlemeleri orijinal halleriyle korunmalıdır."
)

# Canlı dikte (V2) ayarları
LIVE_COMPUTE_TYPE = os.getenv("DINLE_LIVE_COMPUTE_TYPE", "int8")
LIVE_FRAME_MS = int(os.getenv("DINLE_LIVE_FRAME_MS", "120"))
LIVE_SILENCE_THRESHOLD = float(os.getenv("DINLE_LIVE_SILENCE_THRESHOLD", "0.004"))
LIVE_MIN_SPEECH_SECONDS = float(os.getenv("DINLE_LIVE_MIN_SPEECH_SECONDS", "0.24"))
LIVE_MAX_CHUNK_SECONDS = float(os.getenv("DINLE_LIVE_MAX_CHUNK_SECONDS", "1.4"))
LIVE_TRAILING_SILENCE_SECONDS = float(os.getenv("DINLE_LIVE_TRAILING_SILENCE_SECONDS", "0.32"))
LIVE_PREROLL_SECONDS = float(os.getenv("DINLE_LIVE_PREROLL_SECONDS", "0.12"))
LIVE_QUEUE_MAXSIZE = int(os.getenv("DINLE_LIVE_QUEUE_MAXSIZE", "32"))
LIVE_INPUT_DEVICE = _get_optional_int(os.getenv("DINLE_INPUT_DEVICE"))

# Logging yapılandırması
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_LEVEL = logging.INFO


def setup_logging():
    """Uygulama genelinde loglama yapılandırmasını başlat"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    logging.basicConfig(
        level=LOG_LEVEL,
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
        ],
        force=True,
    )


def is_recording():
    """Kayıt durumunu tutan global flag — hotkey.py tarafından kullanılır"""
    return _state.is_recording


def set_recording(value: bool):
    """Kayıt durumunu güncelle"""
    _state.is_recording = value


def is_processing():
    """İşlem durumunu tutan global flag — pipeline çalışırken True"""
    return _state.is_processing


def set_processing(value: bool):
    """İşlem durumunu güncelle"""
    _state.is_processing = value


class _AppState:
    """Uygulama genelinde paylaşılan durum"""
    def __init__(self):
        self.is_recording = False
        self.is_processing = False
        self._active_model = ACTIVE_MODEL
        self.selected_input_device = LIVE_INPUT_DEVICE
        self.live_dictation_model: str = LIVE_DICTATION_MODEL

    @property
    def active_model(self) -> ASRModel:
        return self._active_model

    @active_model.setter
    def active_model(self, model: ASRModel):
        self._active_model = model


_state = _AppState()
