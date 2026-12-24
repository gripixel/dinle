"""Dinle - Ses kayıt modülü

sounddevice ile 16kHz mono kayıt yapar,
scipy.io.wavfile ile geçici WAV dosyasına yazar.
"""

import logging
import tempfile
import os

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

from dinle.config import SAMPLE_RATE, CHANNELS, MIN_RECORDING_DURATION

logger = logging.getLogger(__name__)


class AudioRecorder:
    """Ses kayıt sınıfı — başlat/durdur mekanizması ile kayıt yapar"""

    def __init__(self):
        self._frames = []
        self._stream = None
        self._is_recording = False

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    def start(self):
        """Kaydı başlat"""
        if self._is_recording:
            logger.warning("Kayıt zaten devam ediyor")
            return

        self._frames = []
        logger.info("Ses kaydı başlatıldı (%d Hz, %d kanal)", SAMPLE_RATE, CHANNELS)

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            callback=self._audio_callback,
        )
        self._stream.start()
        self._is_recording = True

    def _audio_callback(self, indata, frames, time_info, status):
        """sounddevice geri çağırma — kayıt verisini biriktir"""
        if status:
            logger.warning("Kayıt durumu: %s", status)
        self._frames.append(indata.copy())

    def stop(self) -> str | None:
        """Kaydı durdur ve geçici WAV dosya yolunu döndür

        Returns:
            Geçici WAV dosyasının yolu veya kayıt çok kısası None
        """
        if not self._is_recording:
            logger.warning("Aktif kayıt yok")
            return None

        self._stream.stop()
        self._stream.close()
        self._is_recording = False

        if not self._frames:
            logger.warning("Kayıt verisi boş")
            return None

        # Kayıt verisini birleştir
        audio_data = np.concatenate(self._frames, axis=0)

        # Kayıt süresini hesapla
        duration = len(audio_data) / SAMPLE_RATE
        logger.info("Kayıt süresi: %.2f saniye", duration)

        # Çok kısa kayıtları yoksay
        if duration < MIN_RECORDING_DURATION:
            logger.warning(
                "Kayıt çok kısa (%.2f sn, minimum %.1f sn), yoksayılıyor",
                duration,
                MIN_RECORDING_DURATION,
            )
            return None

        # float32 -> int16 dönüşümü (WAV için)
        audio_int16 = (audio_data * 32767).astype(np.int16)

        # Geçici WAV dosyasına yaz
        temp_file = tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False,
            prefix="dinle_",
        )
        temp_path = temp_file.name
        temp_file.close()

        wavfile.write(temp_path, SAMPLE_RATE, audio_int16)
        logger.info("Ses dosyası kaydedildi: %s", temp_path)

        return temp_path

    def cancel(self):
        """Kaydı iptal et (dosya oluşturmadan)"""
        if self._is_recording:
            self._stream.stop()
            self._stream.close()
            self._is_recording = False
            self._frames = []
            logger.info("Kayıt iptal edildi")


def cleanup_temp_file(path: str):
    """Geçici WAV dosyasını sil

    Args:
        path: Silinecek dosya yolu
    """
    try:
        if path and os.path.exists(path):
            os.remove(path)
            logger.debug("Geçici dosya silindi: %s", path)
    except OSError as e:
        logger.warning("Geçici dosya silinemedi: %s - %s", path, e)