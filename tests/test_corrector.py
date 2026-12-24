import unittest
from unittest.mock import patch

from dinle.corrector import correct_text


class CorrectorTests(unittest.TestCase):
    def test_skips_correction_when_api_key_missing(self):
        with patch("dinle.corrector.MINIMAX_API_KEY", ""), patch(
            "dinle.corrector._get_client",
            side_effect=AssertionError("_get_client should not be called"),
        ):
            self.assertEqual(correct_text("Merhaba dunya"), "Merhaba dunya")


if __name__ == "__main__":
    unittest.main()
