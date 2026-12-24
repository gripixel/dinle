"""Dinle - Transkripsiyon modülü

Aktif ASR modeline göre ses dosyasını metne çevirir.
Whisper modelleri CPU (faster-whisper) veya DirectML GPU üzerinde çalışır.
"""

import logging

from dinle.models import get_active_model, get_whisper_model

logger = logging.getLogger(__name__)


def transcribe_with_whisper(wav_path: str, model_name: str) -> str:
    """Belirli Whisper modeli ile dosya transkripsiyonu yap.

    Not: Geriye uyumluluk için hem faster-whisper'ın ham
    `(segments, info)` çıktısını hem de proje içi wrapper'ın
    `(text, detected_lang)` çıktısını destekler.
    """
    model = get_whisper_model(model_name=model_name)
    result = model.transcribe(wav_path, language=None, beam_size=5)

    # Wrapper formatı: (text, detected_lang)
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], str)
    ):
        return result[0].strip()

    # faster-whisper ham formatı: (segments, info)
    if isinstance(result, tuple) and len(result) == 2:
        segments, _info = result
        return " ".join(segment.text.strip() for segment in segments if getattr(segment, "text", "")).strip()

    # Beklenmedik bir formatta dönerse metne zorla çevir.
    return str(result).strip()


def transcribe(wav_path: str) -> str:
    """Aktif modele göre transkripsiyon yap

    Args:
        wav_path: WAV dosyasının yolu

    Returns:
        Transkribe edilmiş metin
    """
    active = get_active_model()
    logger.info("Transkripsiyon başlatılıyor - Model: %s", active.value)

    try:
        model = get_whisper_model(model_name=active.value)
        text, detected_lang = model.transcribe(wav_path, language=None)

        if not text:
            logger.warning("Whisper boş sonuç döndü")
            return ""

        logger.info(
            "Whisper transkripsiyonu tamamlandı (%d karakter, dil: %s)",
            len(text),
            detected_lang,
        )
        return text

    except Exception as e:
        logger.error("Whisper transkripsiyon hatası: %s", e)
        raise
