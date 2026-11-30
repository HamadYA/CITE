"""Export the original file bytes with the same indexing used by cite-select."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cite_kfs.export_frames import export_files, main, publish


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.frames = self.root / "frames"
        self.frames.mkdir()
        self.manifest = self.root / "selected_frames.json"

    def write_manifest(self, selection):
        self.manifest.write_text(json.dumps(selection), encoding="utf-8")

    def test_flat_default_destination_and_rerun(self):
        # Deliberately opaque bytes: an export must never decode or re-encode the images.
        (self.frames / "00100.PNG").write_bytes(b"later PNG")
        (self.frames / "00004.jpg").write_bytes(b"earlier JPEG")
        (self.frames / "notes.txt").write_text("ignore me", encoding="utf-8")
        self.write_manifest({"different-from-folder": {"selected_frames": {"7": [1]}}})
        args = ["--frames", str(self.frames), "--manifest", str(self.manifest)]
        main(args)
        exported = self.root / "keyframes/different-from-folder/7/00100.PNG"
        before = exported.stat().st_mtime_ns
        main(args)
        self.assertEqual(exported.stat().st_mtime_ns, before)
        self.assertEqual(exported.read_bytes(), b"later PNG")
        self.assertFalse((exported.parent / "00004.jpg").exists())

    def test_dataset_nested_video_and_metadata_frame_order(self):
        vid = "LV-VIS/test/00008"
        folder = self.frames / vid
        folder.mkdir(parents=True)
        (folder / "00002.jpg").write_bytes(b"original JPEG")
        (folder / "00011.png").write_bytes(b"original PNG")
        (folder / "00001.png").write_bytes(b"extra file outside metadata")
        metadata = self.root / "metadata.json"
        metadata.write_text(json.dumps({"videos": {vid: {"frames": ["00011.png", "00002"],
                                                         "expressions": {"9": {}, "10": {}}}}}))
        self.write_manifest({vid: {"selected_frames": {"9": [0], "10": [0, 1]}},
                             "another": {"selected_frames": {"0": [0]}}})
        files = export_files(self.manifest, self.frames, metadata, vid)
        dest = self.root / "export"
        dest.mkdir()  # Support an empty output directory supplied by the caller.
        self.assertEqual(publish(dest, files), "Exported")
        self.assertEqual((dest / vid / "9/00002.jpg").read_bytes(), b"original JPEG")
        self.assertEqual((dest / vid / "10/00011.png").read_bytes(), b"original PNG")
        self.assertEqual(len(list(dest.rglob("*.*"))), 3)

    def test_invalid_selections_paths_and_external_links(self):
        (self.frames / "00000.jpg").write_bytes(b"frame")
        for vid, eid, indices in [
            ("../bad", "0", [0]), ("a/../b", "0", [0]), ("/outside", "0", [0]),
            ("clip", "../bad", [0]), ("clip", "0", [-1]), ("clip", "0", [True]),
            ("clip", "0", [1]), ("clip", "0", [0, 0]), ("clip", "0", []),
        ]:
            with self.subTest(vid=vid, eid=eid, indices=indices):
                self.write_manifest({vid: {"selected_frames": {eid: indices}}})
                with self.assertRaises(ValueError):
                    export_files(self.manifest, self.frames, None, None)
        external = self.root / "external.png"
        external.write_bytes(b"outside source")
        try:
            (self.frames / "00001.png").symlink_to(external)
        except OSError:
            self.skipTest("Creating file symlinks is unavailable")
        self.write_manifest({"clip": {"selected_frames": {"0": [1]}}})
        with self.assertRaisesRegex(ValueError, "outside"):
            export_files(self.manifest, self.frames, None, None)

    def test_interrupted_copy_and_stale_output(self):
        source = self.frames / "00000.png"
        source.write_bytes(b"original")
        self.write_manifest({"clip": {"selected_frames": {"0": [0], "1": [0]}}})
        files = export_files(self.manifest, self.frames, None, None)
        dest = self.root / "export"
        with patch("cite_kfs.export_frames.shutil.copyfile", side_effect=OSError("copy failed")):
            with self.assertRaisesRegex(OSError, "copy failed"):
                publish(dest, files)
        self.assertFalse(dest.exists())
        self.assertFalse(list(self.root.glob(".cite-export-*")))
        publish(dest, files)
        saved = dest / "clip/0/00000.png"
        saved.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "differs"):
            publish(dest, files)
        self.assertEqual(saved.read_bytes(), b"modified")
        saved.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            publish(dest, files)
        saved.write_bytes(source.read_bytes())
        (dest / "stale-file").touch()
        with self.assertRaisesRegex(ValueError, "unexpected"):
            publish(dest, files)


if __name__ == "__main__":
    unittest.main()
