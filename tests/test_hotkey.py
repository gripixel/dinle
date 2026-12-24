import unittest
from unittest.mock import MagicMock, patch

from dinle.hotkey import _type_to_active_window


class HotkeyTests(unittest.TestCase):
    def test_types_text_without_clipboard(self):
        fake_keyboard = MagicMock()

        with patch("dinle.hotkey._keyboard", fake_keyboard), patch("dinle.hotkey.time.sleep"):
            _type_to_active_window("Merhaba dunya")

        fake_keyboard.type.assert_called_once_with("Merhaba dunya")


if __name__ == "__main__":
    unittest.main()
