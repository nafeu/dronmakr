import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from dronmakr.apps.folysplitr import _fill_silent_channel


class FillSilentChannelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "take.wav"
        t = np.linspace(0, 1, 4800, endpoint=False)
        self.tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, left, right):
        sf.write(str(self.path), np.column_stack([left, right]), 48000, subtype="PCM_16")

    def _read(self):
        audio, _ = sf.read(str(self.path), always_2d=True, dtype="float32")
        return audio

    def test_left_only_is_duplicated_to_right(self):
        self._write(self.tone, np.zeros_like(self.tone))
        self.assertTrue(_fill_silent_channel(self.path))
        audio = self._read()
        np.testing.assert_array_equal(audio[:, 0], audio[:, 1])
        self.assertGreater(np.max(np.abs(audio[:, 1])), 0.4)
        self.assertEqual(sf.info(str(self.path)).subtype, "PCM_16")

    def test_right_only_is_duplicated_to_left(self):
        self._write(np.zeros_like(self.tone), self.tone)
        self.assertTrue(_fill_silent_channel(self.path))
        audio = self._read()
        np.testing.assert_array_equal(audio[:, 0], audio[:, 1])

    def test_true_stereo_is_untouched(self):
        self._write(self.tone, 0.3 * self.tone[::-1])
        before = self.path.read_bytes()
        self.assertFalse(_fill_silent_channel(self.path))
        self.assertEqual(before, self.path.read_bytes())

    def test_full_silence_is_untouched(self):
        self._write(np.zeros_like(self.tone), np.zeros_like(self.tone))
        self.assertFalse(_fill_silent_channel(self.path))


if __name__ == "__main__":
    unittest.main()
