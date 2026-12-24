import unittest
from unittest.mock import patch

from dinle.transcriber import transcribe


class _DummyModel:
    def __init__(self, text, detected_lang="tr"):
        self._text = text
        self._detected_lang = detected_lang

    def transcribe(self, audio_input, **kwargs):
        return self._text, self._detected_lang


class TranscriberTests(unittest.TestCase):
    def test_transcribe_returns_text(self):
        model = _DummyModel("Merhaba dünya", "tr")

        with patch("dinle.transcriber.get_whisper_model", return_value=model):
            result = transcribe("dummy.wav")

        self.assertEqual(result, "Merhaba dünya")

    def test_transcribe_empty_result(self):
        model = _DummyModel("", "tr")

        with patch("dinle.transcriber.get_whisper_model", return_value=model):
            result = transcribe("dummy.wav")

        self.assertEqual(result, "")

    def test_transcribe_multiple_words(self):
        model = _DummyModel("ilk cümle ikinci cümle", "tr")

        with patch("dinle.transcriber.get_whisper_model", return_value=model):
            result = transcribe("dummy.wav")

        self.assertEqual(result, "ilk cümle ikinci cümle")


if __name__ == "__main__":
    unittest.main()
