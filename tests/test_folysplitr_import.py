import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

from dronmakr.apps import folysplitr


def _fake_convert(source_path, target_path):
    Path(target_path).write_bytes(b"RIFFfake")
    return True, ""


class FolysplitrImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "recordings").mkdir()
        app = Flask(__name__)
        self.patches = [
            patch.object(folysplitr, "ROOT_DIR", self.root),
            patch.object(folysplitr, "RECORDINGS_DIR", self.root / "recordings"),
            patch.object(folysplitr, "ensure_recordings_dir", lambda: self.root / "recordings"),
            patch.object(folysplitr, "ensure_splits_dirs", lambda: self.root / "splits"),
            patch.object(folysplitr, "_convert_to_wav", _fake_convert),
        ]
        for p in self.patches:
            p.start()
        folysplitr.register_folysplitr(app)
        self.client = app.test_client()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def _post(self, name, source="import"):
        return self.client.post(
            "/api/folysplitr/recordings",
            data={"source": source, "file": (io.BytesIO(b"audio-bytes"), name)},
            content_type="multipart/form-data",
        )

    def test_import_renames_to_timestamped_wav(self):
        res = self._post("My Door Slam.mp3")
        payload = res.get_json()
        self.assertTrue(payload["ok"])
        self.assertRegex(payload["filename"], r"^\d{8}_\d{6}_My_Door_Slam\.wav$")
        self.assertTrue((self.root / "recordings" / payload["filename"]).exists())

    def test_import_rejects_unsupported_extension(self):
        res = self._post("notes.txt")
        self.assertEqual(res.status_code, 400)
        self.assertFalse(res.get_json()["ok"])

    def test_same_name_in_same_second_does_not_overwrite(self):
        first = self._post("hit.wav").get_json()["filename"]
        second = self._post("hit.wav").get_json()["filename"]
        self.assertNotEqual(first, second)
        self.assertEqual(len(list((self.root / "recordings").glob("*.wav"))), 2)


if __name__ == "__main__":
    unittest.main()
