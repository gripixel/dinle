"""Dinle - MiniMax M2.5 API ile bağlamsal düzeltme modülü

OpenAI uyumlu API üzerinden MiniMax M2.5 modelini çağırarak
transkribe edilmiş metni düzeltir.
"""

import logging
import re

from openai import OpenAI

from dinle.config import (
    MINIMAX_API_KEY,
    MINIMAX_BASE_URL,
    MINIMAX_MODEL,
    MINIMAX_TIMEOUT,
    MINIMAX_MAX_RETRIES,
    SYSTEM_PROMPT,
    CORRECTION_ENABLED,
)

logger = logging.getLogger(__name__)

# OpenAI istemcisi — lazy başlatma
_client = None


def _get_client() -> OpenAI:
    """OpenAI uyumlu istemciyi başlat ve döndür"""
    global _client
    if _client is None:
        if not MINIMAX_API_KEY:
            raise ValueError(
                "MINIMAX_API_KEY bulunamadı. .env dosyasında tanımlı mı?"
            )
        _client = OpenAI(
            api_key=MINIMAX_API_KEY,
            base_url=MINIMAX_BASE_URL,
            timeout=MINIMAX_TIMEOUT,
            max_retries=MINIMAX_MAX_RETRIES,
        )
        logger.info("MiniMax API istemcisi başlatıldı: %s", MINIMAX_BASE_URL)
    return _client


def correct_text(raw_text: str) -> str:
    """Transkribe edilmiş metni MiniMax M2.5 ile bağlamsal olarak düzelt

    Düzeltme devre dışı bırakılmışsa veya API anahtarı yoksa orijinal metni döndür.

    Args:
        raw_text: Transkribe edilmiş ham metin

    Returns:
        Düzeltilmiş metin veya düzeltme kapalıysa orijinal metin
    """
    if not raw_text or not raw_text.strip():
        logger.warning("Düzeltme için boş metin alındı")
        return raw_text

    # Düzeltme devre dışıysa orijinal metni döndür
    if not CORRECTION_ENABLED:
        logger.info("Düzeltme devre dışı, orijinal metin döndürülüyor")
        return raw_text

    if not MINIMAX_API_KEY or MINIMAX_API_KEY == "your-api-key-here":
        logger.info("MiniMax API anahtarı ayarlı değil, düzeltme atlanıyor")
        return raw_text

    try:
        client = _get_client()
        logger.info("MiniMax M2.5 düzeltme isteği gönderiliyor...")

        response = client.chat.completions.create(
            model=MINIMAX_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": raw_text},
            ],
            temperature=0.3,
            max_tokens=4096,
        )

        corrected = response.choices[0].message.content or ""
        # Model düşünme metnini cevabın başına ekleyebiliyor
        corrected = re.sub(r"<think>.*?</think>", "", corrected, flags=re.DOTALL).strip()

        if not corrected:
            logger.warning("MiniMax boş yanıt döndü, orijinal metin kullanılıyor")
            return raw_text

        logger.info("Düzeltme tamamlandı (%d → %d karakter)", len(raw_text), len(corrected))
        return corrected

    except ValueError as e:
        logger.error("API yapılandırma hatası: %s", e)
        return raw_text

    except Exception as e:
        logger.error("MiniMax API hatası: %s — Orijinal metin döndürülüyor", e)
        return raw_text
