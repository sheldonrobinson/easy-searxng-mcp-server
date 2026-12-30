"""Tests for common.onnx_metadata (hermetic: stdlib only)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common.onnx_metadata import (  # noqa: E402
    SHERPA_EMBEDDING_METADATA,
    _read_varint,
    _string_entry,
    _varint,
    append_metadata,
    ensure_sherpa_embedding_metadata,
    read_metadata,
)

# A minimal well-formed protobuf record (field 1, varint value 1) used as
# a stand-in for the ONNX model body.
_MODEL_BYTES = b"\x08\x01"


class VarintTests(unittest.TestCase):
    def test_roundtrip(self):
        for value in (0, 1, 127, 128, 300, 2 ** 31):
            decoded, _ = _read_varint(_varint(value), 0)
            self.assertEqual(decoded, value)

    def test_known_encoding(self):
        self.assertEqual(_varint(300), bytes([0xAC, 0x02]))

    def test_read_varint_truncated(self):
        with self.assertRaises(ValueError):
            _read_varint(b"\x80", 0)


class MetadataIOTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "model.onnx")
        self._write(_MODEL_BYTES)
        self.original = self._bytes()

    def _write(self, data):
        with open(self.path, "wb") as handle:
            handle.write(data)

    def _bytes(self):
        with open(self.path, "rb") as handle:
            return handle.read()

    def test_read_metadata_no_metadata(self):
        self.assertEqual(read_metadata(self.path), {})

    def test_read_metadata_garbage_raises(self):
        self._write(b"\xff\xff\xff\xff")
        with self.assertRaises(ValueError):
            read_metadata(self.path)

    def test_append_then_read_roundtrip(self):
        append_metadata(
            self.path,
            [("framework", "3d-speaker"), ("output_dim", "192")],
        )
        self.assertEqual(
            read_metadata(self.path),
            {"framework": "3d-speaker", "output_dim": "192"},
        )

    def test_append_preserves_original_bytes(self):
        append_metadata(self.path, [("framework", "3d-speaker")])
        self.assertTrue(self._bytes().startswith(self.original))

    def test_append_duplicated_records_last_wins_on_read(self):
        # append_metadata is a low-level primitive: calling it twice
        # duplicates the record and the last one wins on read. The
        # idempotent entry point is ensure_sherpa_embedding_metadata.
        append_metadata(self.path, [("framework", "3d-speaker")])
        append_metadata(self.path, [("framework", "3d-speaker")])
        self.assertEqual(read_metadata(self.path), {"framework": "3d-speaker"})

    def test_string_entry_layout(self):
        self.assertEqual(_string_entry("a", "b"), b"\x0a\x01a\x12\x01b")


class EnsureMetadataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.path = os.path.join(self.dir, "model.onnx")

    def _write(self, data):
        with open(self.path, "wb") as handle:
            handle.write(data)

    def _bytes(self):
        with open(self.path, "rb") as handle:
            return handle.read()

    def test_patches_raw_export(self):
        self._write(_MODEL_BYTES)
        self.assertTrue(ensure_sherpa_embedding_metadata(self.path))
        meta = read_metadata(self.path)
        for key, value in SHERPA_EMBEDDING_METADATA:
            self.assertEqual(meta.get(key), value)
        self.assertTrue(self._bytes().startswith(_MODEL_BYTES))

    def test_idempotent(self):
        self._write(_MODEL_BYTES)
        self.assertTrue(ensure_sherpa_embedding_metadata(self.path))
        snapshot = self._bytes()
        self.assertFalse(ensure_sherpa_embedding_metadata(self.path))
        self.assertEqual(self._bytes(), snapshot)

    def test_skips_when_framework_present(self):
        self._write(_MODEL_BYTES)
        append_metadata(self.path, [("framework", "3d-speaker")])
        snapshot = self._bytes()
        self.assertFalse(ensure_sherpa_embedding_metadata(self.path))
        self.assertEqual(self._bytes(), snapshot)

    def test_skips_when_model_type_present(self):
        self._write(_MODEL_BYTES)
        append_metadata(self.path, [("model_type", "some-impl")])
        snapshot = self._bytes()
        self.assertFalse(ensure_sherpa_embedding_metadata(self.path))
        self.assertEqual(self._bytes(), snapshot)

    def test_fills_only_missing_keys(self):
        self._write(_MODEL_BYTES)
        append_metadata(self.path, [("sample_rate", "16000")])
        self.assertTrue(ensure_sherpa_embedding_metadata(self.path))
        meta = read_metadata(self.path)
        self.assertEqual(meta.get("sample_rate"), "16000")
        self.assertEqual(meta.get("framework"), "3d-speaker")
        # The pre-existing record must not have been duplicated.
        self.assertEqual(self._bytes().count(b"sample_rate"), 1)

    def test_missing_file_returns_false(self):
        self.assertFalse(
            ensure_sherpa_embedding_metadata(
                os.path.join(self.dir, "nope.onnx")
            )
        )

    def test_empty_path_returns_false(self):
        self.assertFalse(ensure_sherpa_embedding_metadata(None))
        self.assertFalse(ensure_sherpa_embedding_metadata(""))

    def test_unparseable_file_returns_false(self):
        self._write(b"\xff\xff\xff\xff")
        snapshot = self._bytes()
        self.assertFalse(ensure_sherpa_embedding_metadata(self.path))
        self.assertEqual(self._bytes(), snapshot)


if __name__ == "__main__":
    unittest.main()
