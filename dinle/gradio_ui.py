"""Dinle - Gradio tabanlı test arayüzü (opsiyonel)

Ses dosyası yükleme → transkripsiyon → düzeltme akışı sunar.
Model seçimi ve ham/düzeltilmiş metin karşılaştırma imkanı sağlar.
Komut satırından: python -m dinle.gradio_ui
"""

import logging

import gradio as gr

from dinle.config import CORRECTION_ENABLED, LIVE_MODEL_OPTIONS
from dinle.transcriber import transcribe_with_whisper
from dinle.corrector import correct_text

logger = logging.getLogger(__name__)


def _transcribe_and_correct(audio_path: str, model_choice: str, do_correction: bool):
    """Ses dosyasını transkribe et ve isteğe bağlı olarak düzelt

    Args:
        audio_path: Yüklenen ses dosyası yolu
        model_choice: Seçilen model adı
        do_correction: Düzeltme yapılsın mı

    Returns:
        (ham_metin, düzeltilmiş_metin) tuple
    """
    if not audio_path:
        return "", ""

    try:
        # Model adını bul
        model_name = None
        for model_id, model_label in LIVE_MODEL_OPTIONS:
            if model_id == model_choice or model_label == model_choice:
                model_name = model_id
                break

        if model_name is None:
            return "Gecersiz model secimi", ""

        # Transkripsiyon
        raw_text = transcribe_with_whisper(audio_path, model_name)

        if not raw_text:
            return "(Transkripsiyon bos)", ""

        # Düzeltme
        if do_correction:
            corrected_text = correct_text(raw_text)
        else:
            corrected_text = raw_text

        return raw_text, corrected_text

    except Exception as e:
        logger.error("Gradio UI hatası: %s", e, exc_info=True)
        return f"Hata: {e}", ""


def create_ui():
    """Gradio arayüzü oluştur ve döndür"""
    model_choices = [model_id for model_id, _ in LIVE_MODEL_OPTIONS]

    with gr.Blocks(title="Dinle - Test Arayuzu") as demo:
        gr.Markdown("# Dinle - Transkripsiyon Test Arayuzu")
        gr.Markdown("Ses dosyasi yukleyin, model secin ve transkripsiyon sonucunu goruntuleyin.")

        with gr.Row():
            with gr.Column():
                audio_input = gr.Audio(
                    label="Ses Dosyasi",
                    type="filepath",
                    sources=["upload", "microphone"],
                )
                model_dropdown = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[0],
                    label="Whisper Modeli",
                )
                correction_checkbox = gr.Checkbox(
                    value=CORRECTION_ENABLED,
                    label="MiniMax M2.5 ile duzeltme",
                )
                run_button = gr.Button("Transkribe Et", variant="primary")

            with gr.Column():
                raw_output = gr.Textbox(label="Ham Transkripsiyon", lines=8)
                corrected_output = gr.Textbox(label="Duzeltilmis Metin", lines=8)

        run_button.click(
            fn=_transcribe_and_correct,
            inputs=[audio_input, model_dropdown, correction_checkbox],
            outputs=[raw_output, corrected_output],
        )

    return demo


def main():
    """Gradio UI'yi başlat"""
    import dinle.config
    dinle.config.setup_logging()

    demo = create_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )


if __name__ == "__main__":
    main()
