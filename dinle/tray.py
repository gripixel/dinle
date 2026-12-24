"""Dinle V2 - sistem tepsisi ikonu ve basit menü yönetimi."""

import logging
from functools import partial

import pystray
from PIL import Image, ImageDraw

from dinle.config import APP_NAME, HOTKEY, LIVE_MODEL_OPTIONS, _state
from dinle.live_dictation import (
    format_input_device_label,
    get_selected_input_device_index,
    get_selected_input_device_label,
    list_input_devices,
)

logger = logging.getLogger(__name__)

# Simge renkleri
_ICON_BG_COLOR = (59, 130, 246)       # Mavi arka plan
_ICON_FG_COLOR = (255, 255, 255)       # Beyaz mikrofon
_ICON_SIZE = 64                          # Simge boyutu


def _create_icon_image() -> Image.Image:
    """Pillow ile mavi daire içinde beyaz mikrofon ikonu oluştur

    Returns:
        PIL Image nesnesi
    """
    img = Image.new("RGBA", (_ICON_SIZE, _ICON_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Mavi daire arka plan
    draw.ellipse(
        [4, 4, _ICON_SIZE - 4, _ICON_SIZE - 4],
        fill=_ICON_BG_COLOR,
    )

    # Basitleştirilmiş mikrofon şekli
    cx, cy = _ICON_SIZE // 2, _ICON_SIZE // 2

    # Mikrofon gövdesi (dikey dikdörtgen, yuvarlatılmış köşeler)
    mic_width = 8
    mic_height = 20
    mic_x1 = cx - mic_width // 2
    mic_y1 = cy - mic_height // 2 - 4
    mic_x2 = cx + mic_width // 2
    mic_y2 = cy + mic_height // 2 - 4
    draw.rounded_rectangle(
        [mic_x1, mic_y1, mic_x2, mic_y2],
        radius=4,
        fill=_ICON_FG_COLOR,
    )

    # Mikrofon yayı (yarım daire)
    arc_width = 24
    arc_y = mic_y2 - 2
    draw.arc(
        [
            cx - arc_width // 2,
            arc_y - 6,
            cx + arc_width // 2,
            arc_y + 10,
        ],
        start=0,
        end=180,
        fill=_ICON_FG_COLOR,
        width=2,
    )

    # Mikrofon tabanı (dikey çizgi)
    draw.line(
        [(cx, arc_y + 8), (cx, arc_y + 16)],
        fill=_ICON_FG_COLOR,
        width=2,
    )

    # Yatay taban çizgisi
    draw.line(
        [(cx - 6, arc_y + 16), (cx + 6, arc_y + 16)],
        fill=_ICON_FG_COLOR,
        width=2,
    )

    return img


def _create_menu():
    """Sistem tepsisi sağ tık menüsü oluştur."""

    def on_model_select(icon, item, model_name):
        from dinle.hotkey import apply_model_selection
        apply_model_selection(model_name)
        _refresh_menu()

    def on_microphone_select(icon, item, device_index):
        from dinle.hotkey import apply_microphone_selection
        apply_microphone_selection(device_index)
        _refresh_menu()

    def on_quit(icon, item):
        logger.info("Uygulama kapatılıyor (tray menüsü)")
        icon.stop()

    # --- Model seçim alt menüsü ---
    model_items = []
    for model_id, model_label in LIVE_MODEL_OPTIONS:
        model_items.append(
            pystray.MenuItem(
                model_label,
                partial(on_model_select, model_name=model_id),
                checked=lambda item, mid=model_id: _state.live_dictation_model == mid,
                radio=True,
            )
        )

    # --- Mikrofon seçim alt menüsü ---
    selected_device = get_selected_input_device_index()
    input_devices = list_input_devices()
    microphone_items = [
        pystray.MenuItem(
            "Sistem varsayilani",
            partial(on_microphone_select, device_index=None),
            checked=lambda item, selected=selected_device: selected is None,
            radio=True,
        )
    ]

    if input_devices:
        microphone_items.append(pystray.Menu.SEPARATOR)
        for device in input_devices:
            microphone_items.append(
                pystray.MenuItem(
                    format_input_device_label(device),
                    partial(on_microphone_select, device_index=device["id"]),
                    checked=lambda item, selected=selected_device, device_id=device["id"]: selected == device_id,
                    radio=True,
                )
            )
    else:
        microphone_items.append(
            pystray.MenuItem(
                "Kullanilabilir mikrofon bulunamadi",
                lambda icon, item: None,
                enabled=False,
            )
        )

    return pystray.Menu(
        pystray.MenuItem(
            "Dinle V2 - Canli Dikte",
            lambda icon, item: None,
            enabled=False,
        ),
        pystray.MenuItem(
            lambda text: f"Model: {_state.live_dictation_model}",
            lambda icon, item: None,
            enabled=False,
        ),
        pystray.MenuItem(
            lambda text: f"Kisayol: {HOTKEY}",
            lambda icon, item: None,
            enabled=False,
        ),
        pystray.MenuItem(
            lambda text: f"Mikrofon: {get_selected_input_device_label()}",
            lambda icon, item: None,
            enabled=False,
        ),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Model Sec", pystray.Menu(*model_items)),
        pystray.MenuItem("Mikrofon Sec", pystray.Menu(*microphone_items)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Cikis", on_quit),
    )


def _update_icon_title():
    """İkon başlığını güncelle."""
    if _tray_icon:
        _tray_icon.title = f"{APP_NAME} - Canli Dikte V2"


def _refresh_menu():
    """Tepsi menüsünü son cihaz bilgisiyle yenile."""
    if _tray_icon:
        _tray_icon.menu = _create_menu()
        _tray_icon.update_menu()


_tray_icon = None


def create_tray_icon():
    """Sistem tepsisi ikonu oluştur ve döndür"""
    global _tray_icon

    icon_image = _create_icon_image()
    menu = _create_menu()

    _tray_icon = pystray.Icon(
        name=APP_NAME,
        icon=icon_image,
        title=f"{APP_NAME} - Canli Dikte V2",
        menu=menu,
    )

    logger.info("Sistem tepsisi ikonu oluşturuldu")
    return _tray_icon


def run_tray(icon: pystray.Icon):
    """Sistem tepsisi ikonunu çalıştır (ayrı thread'de çağrılacak)"""
    icon.run()


def stop_tray():
    """Sistem tepsisi ikonunu durdur"""
    global _tray_icon
    if _tray_icon:
        _tray_icon.stop()
        logger.info("Sistem tepsisi ikonu durduruldu")
        _tray_icon = None
