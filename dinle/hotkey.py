"""Dinle V2 - canlı dikte için klavye kısayol dinleyicisi."""

import logging
import threading
import time

from pynput.keyboard import Controller, GlobalHotKeys

from dinle.config import HOTKEY, _state
from dinle.live_dictation import LiveDictationSession, set_selected_input_device

logger = logging.getLogger(__name__)

_keyboard = Controller()
_session = LiveDictationSession(text_sink=lambda text: _type_to_active_window(text))
_hotkey_lock = threading.Lock()
_last_hotkey_time = 0.0
_HOTKEY_DEBOUNCE_SECONDS = 0.5


def _on_hotkey():
    """Ctrl+Shift+D ile canlı dikte oturumunu aç/kapat."""
    global _last_hotkey_time

    now = time.monotonic()
    if now - _last_hotkey_time < _HOTKEY_DEBOUNCE_SECONDS:
        return

    if not _hotkey_lock.acquire(blocking=False):
        return

    try:
        _last_hotkey_time = now

        if not _session.is_running:
            _state.is_recording = True
            logger.info("🎙️ Canlı dikte başlatılıyor...")
            try:
                _session.start()
                logger.info("Canlı dikte aktif. Konuşurken metin doğrudan yazılacak.")
            except Exception as e:
                logger.error("Canlı dikte başlatma hatası: %s", e, exc_info=True)
                _state.is_recording = False
        else:
            _state.is_recording = False
            logger.info("⏹️ Canlı dikte durduruluyor...")
            _session.stop()
    finally:
        _hotkey_lock.release()


def _type_to_active_window(text: str):
    """Metni aktif imleç konumuna gerçek klavye yazımı gibi gönder."""
    if not text:
        return

    time.sleep(0.1)
    _keyboard.type(text)
    logger.info("Metin aktif pencereye doğrudan yazıldı")


def apply_model_selection(model_name: str):
    """Canlı dikte modelini değiştir; aktifse yeniden başlat."""
    was_running = _session.is_running
    if was_running:
        logger.info("Model değişikliği uygulanıyor, canlı dikte yeniden başlatılacak")
        _session.stop()
        time.sleep(0.3)

    _state.live_dictation_model = model_name
    logger.info("Canlı dikte modeli değiştirildi: %s", model_name)

    if was_running:
        try:
            _session.start()
            _state.is_recording = True
        except Exception as exc:
            logger.error("Model değişiminden sonra canlı dikte açılamadı: %s", exc, exc_info=True)
            _state.is_recording = False


def apply_microphone_selection(device_index: int | None):
    """Mikrofon seçimini uygula; canlı dikte açıksa yeniden başlat."""
    was_running = _session.is_running
    if was_running:
        logger.info("Mikrofon değişikliği uygulanıyor, canlı dikte yeniden başlatılacak")
        _session.stop()
        time.sleep(0.3)

    try:
        set_selected_input_device(device_index)
    except Exception as exc:
        logger.error("Mikrofon seçilemedi: %s", exc)
        if was_running:
            _state.is_recording = False
        return

    if was_running:
        try:
            _session.start()
            _state.is_recording = True
        except Exception as exc:
            logger.error(
                "Mikrofon değişiminden sonra canlı dikte açılamadı: %s",
                exc,
                exc_info=True,
            )
            _state.is_recording = False


def start_hotkey_listener():
    """Klavye kısayol dinleyicisini başlat (bloklamayan)"""
    hotkey = GlobalHotKeys({
        HOTKEY: _on_hotkey,
    })
    hotkey.start()
    logger.info("Kısayol dinleyicisi başlatıldı: %s", HOTKEY)
    return hotkey


def stop_hotkey_listener(hotkey: GlobalHotKeys):
    """Klavye kısayol dinleyicisini durdur"""
    _session.stop()
    if hotkey:
        hotkey.stop()
        logger.info("Kısayol dinleyicisi durduruldu")
