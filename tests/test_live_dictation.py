import unittest
from unittest.mock import patch

import numpy as np
import queue

from dinle.live_dictation import (
    LiveDictationSession,
    SpeechChunker,
    _resample_audio,
    get_selected_input_device_label,
    list_input_devices,
    set_selected_input_device,
)


class LiveDictationChunkerTests(unittest.TestCase):
    def tearDown(self):
        set_selected_input_device(None)

    def test_flushes_after_trailing_silence(self):
        chunker = SpeechChunker(
            sample_rate=10,
            silence_threshold=0.1,
            min_speech_seconds=0.2,
            max_chunk_seconds=2.0,
            trailing_silence_seconds=0.2,
            preroll_seconds=0.1,
        )

        self.assertIsNone(chunker.add_audio(np.array([0.0], dtype=np.float32)))
        self.assertIsNone(chunker.add_audio(np.array([0.5, 0.5], dtype=np.float32)))
        ready = chunker.add_audio(np.array([0.0, 0.0], dtype=np.float32))

        self.assertIsNotNone(ready)
        self.assertGreaterEqual(len(ready), 4)

    def test_ignores_too_short_noise(self):
        chunker = SpeechChunker(
            sample_rate=10,
            silence_threshold=0.1,
            min_speech_seconds=0.5,
            max_chunk_seconds=2.0,
            trailing_silence_seconds=0.2,
            preroll_seconds=0.1,
        )

        self.assertIsNone(chunker.add_audio(np.array([0.8, 0.8], dtype=np.float32)))
        self.assertIsNone(chunker.add_audio(np.array([0.0, 0.0], dtype=np.float32)))
        self.assertIsNone(chunker.flush(force=False))

    def test_session_replaces_oldest_frame_when_queue_full(self):
        session = LiveDictationSession(text_sink=lambda text: None)
        session._audio_queue = queue.Queue(maxsize=2)
        session._audio_queue.put_nowait(np.array([1.0], dtype=np.float32))
        session._audio_queue.put_nowait(np.array([2.0], dtype=np.float32))

        session._enqueue_control(np.array([3.0], dtype=np.float32), replace_oldest=True)

        first = session._audio_queue.get_nowait()
        second = session._audio_queue.get_nowait()
        self.assertEqual(first.tolist(), [2.0])
        self.assertEqual(second.tolist(), [3.0])

    def test_start_can_be_retried_when_microphone_is_missing(self):
        session = LiveDictationSession(text_sink=lambda text: None)

        with patch("dinle.live_dictation.get_whisper_model"), patch(
            "dinle.live_dictation.sd.query_devices", side_effect=RuntimeError("mikrofon yok")
        ):
            with self.assertRaises(RuntimeError):
                session.start()

        self.assertFalse(session.is_running)

    def test_list_input_devices_filters_output_only_devices(self):
        fake_devices = [
            {"name": "Hoparlor", "max_input_channels": 0, "default_samplerate": 48000, "hostapi": 0},
            {"name": "USB Mic", "max_input_channels": 1, "default_samplerate": 44100, "hostapi": 0},
        ]
        fake_hostapis = [{"name": "WASAPI"}]

        with patch("dinle.live_dictation.sd.query_devices", return_value=fake_devices), patch(
            "dinle.live_dictation.sd.query_hostapis",
            return_value=fake_hostapis,
        ):
            devices = list_input_devices()

        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["name"], "USB Mic")
        self.assertEqual(devices[0]["hostapi_name"], "WASAPI")

    def test_selected_input_device_label_uses_selected_device(self):
        fake_devices = [
            {
                "id": 5,
                "name": "USB Mic",
                "max_input_channels": 1,
                "default_samplerate": 44100,
                "hostapi_name": "WASAPI",
            },
        ]

        with patch("dinle.live_dictation.list_input_devices", return_value=fake_devices):
            set_selected_input_device(5)
            label = get_selected_input_device_label()

        self.assertIn("USB Mic", label)

    def test_resample_audio_changes_length_for_target_rate(self):
        audio = np.array([0.0, 0.5, 1.0, 0.5], dtype=np.float32)
        resampled = _resample_audio(audio, from_rate=4, to_rate=8)

        self.assertEqual(len(resampled), 8)


if __name__ == "__main__":
    unittest.main()
