"""Dinle - Uygulama giriş noktası

Tüm modülleri başlatır ve orchestrate eder.
Sistem tepsisi ikonunu ve klavye kısayol dinleyicisini yönetir.
"""

import sys
import os
import logging
import threading
import signal

from dinle.config import APP_NAME, setup_logging
from dinle.hotkey import start_hotkey_listener, stop_hotkey_listener
from dinle.models import warm_up_live_model_async
from dinle.tray import create_tray_icon, run_tray, stop_tray

logger = logging.getLogger(__name__)


def _check_venv():
    """Sanal ortam kontrolü yap, .venv içinde değilse uyarı ver"""
    venv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".venv")
    if not os.path.exists(venv_path):
        logger.warning(
            ".venv dizini bulunamadı! Sanal ortam oluşturun: python -m venv .venv"
        )
        return False

    # Aktif Python yorumlayıcısı .venv içinde mi kontrol et
    prefix = getattr(sys, "real_prefix", None) or getattr(sys, "prefix", "")
    if ".venv" not in prefix and "venv" not in prefix.lower():
        logger.warning(
            "Sanal ortam aktif görünmüyor! .venv\\Scripts\\activate çalıştırın"
        )
        return False

    return True


def main():
    """Ana uygulama giriş noktası"""
    # Loglama yapılandırması
    setup_logging()
    logger.info("%s başlatılıyor...", APP_NAME)

    # Sanal ortam kontrolü
    _check_venv()

    # Sistem tepsisi ikonu oluştur
    tray_icon = create_tray_icon()

    # Klavye kısayol dinleyicisini başlat
    hotkey_listener = start_hotkey_listener()

    # Canlı dikte modelini arka planda hazırla
    warm_up_live_model_async()

    # Tray ikonunu ayrı thread'de çalıştır
    tray_thread = threading.Thread(target=run_tray, args=(tray_icon,), daemon=True)
    tray_thread.start()

    logger.info("%s hazır — Ctrl+Shift+D ile canlı dikteyi açıp kapatın", APP_NAME)
    logger.info("Konuşurken metin aktif imlece doğrudan yazılır")

    # Graceful shutdown sinyali yakalama
    def signal_handler(sig, frame):
        logger.info("Kapatma sinyali alındı: %s", sig)
        _shutdown(hotkey_listener, tray_icon)
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    # Windows'ta SIGTERM desteklenmeyebilir
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, signal_handler)

    try:
        # Ana thread'i canlı tut (tray ikonu daemon thread olarak çalışıyor)
        tray_thread.join()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt alındı")
        _shutdown(hotkey_listener, tray_icon)


def _shutdown(hotkey_listener, tray_icon):
    """Uygulamayı düzgün şekilde kapat"""
    logger.info("Uygulama kapatılıyor...")
    stop_hotkey_listener(hotkey_listener)
    stop_tray()
    logger.info("%s kapatıldı", APP_NAME)


if __name__ == "__main__":
    main()
