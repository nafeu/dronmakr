import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

from dronmakr.apps import folysplitr


class FolysplitrPrepareDragCopyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        (self.root / "recordings").mkdir()
        self.patches = [
            patch.object(folysplitr, "ROOT_DIR", self.root),
            patch.object(folysplitr, "RECORDINGS_DIR", self.root / "recordings"),
        ]
        for p in self.patches:
            p.start()
        app = Flask(__name__)
        folysplitr.register_folysplitr(app)
        self.client = app.test_client()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_copies_active_sample_into_saved(self):
        (self.root / "recordings" / "take.wav").write_bytes(b"RIFFdata")
        res = self.client.post("/api/folysplitr/prepare-drag-copy", json={"path": "recordings/take.wav"})
        self.assertEqual(res.status_code, 200)
        abs_path = Path(res.get_json()["absPath"])
        self.assertEqual(abs_path.parent, self.root / "saved")
        self.assertEqual(abs_path.read_bytes(), b"RIFFdata")
        self.assertTrue((self.root / "recordings" / "take.wav").exists())

        second = self.client.post("/api/folysplitr/prepare-drag-copy", json={"path": "recordings/take.wav"})
        self.assertNotEqual(Path(second.get_json()["absPath"]), abs_path)

    def test_rejects_missing_or_escaping_paths(self):
        for path in ("recordings/missing.wav", "../../etc/passwd", ""):
            res = self.client.post("/api/folysplitr/prepare-drag-copy", json={"path": path})
            self.assertEqual(res.status_code, 404, path)


if __name__ == "__main__":
    unittest.main()
