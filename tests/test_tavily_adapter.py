"""Regression tests for the SearX adapter (Tavily-compatible) and its content extraction."""

import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import llm_search.adapter as adapter  # noqa: E402


class _FakeStream:
    """Minimal sherpa-onnx OfflineStream stand-in."""

    def __init__(self):
        self.accepted = None
        self.result = SimpleNamespace(text="")

    def accept_waveform(self, sample_rate, samples):
        self.accepted = (sample_rate, samples)


class _FakeRecognizer:
    """Minimal sherpa-onnx OfflineRecognizer stand-in."""

    def __init__(self, text="", tokens=None, timestamps=None):
        self.stream = _FakeStream()
        self._text = text
        self._tokens = tokens
        self._timestamps = timestamps
        self.decoded = 0

    def create_stream(self):
        return self.stream

    def decode_stream(self, stream):
        self.decoded += 1
        stream.result = SimpleNamespace(
            text=self._text,
            tokens=self._tokens,
            timestamps=self._timestamps,
        )


class FakeResponse:
    def __init__(self, body, content_type, status=200):
        self.body = body
        self.headers = {"Content-Type": content_type}
        self.status = status
        self.charset = "utf-8"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def read(self):
        return self.body

    async def text(self):
        return self.body.decode(self.charset)


class FakeSession:
    def __init__(self, response):
        self.response = response

    def get(self, *_args, **_kwargs):
        return self.response


class FakeStreamInfo:
    def __init__(self, mimetype=None, charset=None, url=None):
        self.mimetype = mimetype
        self.charset = charset
        self.url = url


class SearXAdapterImportTests(unittest.TestCase):
    def test_aiohttp_is_bound_for_annotations_and_runtime_use(self):
        self.assertIs(adapter.aiohttp, aiohttp)


class CrawledContentTests(IsolatedAsyncioTestCase):
    @staticmethod
    async def fetch(body, content_type, include_raw=False, content_length=2500):
        session = FakeSession(FakeResponse(body, content_type))
        return await adapter.SearXAdapter._fetch_raw_content(
            session,
            "https://example.test/page",
            include_raw,
            content_length,
        )

    @staticmethod
    def xberg_double(markdown):
        """Mock xberg extract returning an ExtractionResult with one document."""
        document = SimpleNamespace(content=markdown)
        result = SimpleNamespace(results=[document], errors=[], summary=None)
        return Mock(return_value=result), result

    async def test_html_uses_trafilatura_and_preserves_raw_content(self):
        html = b"<html><body><article>Article body</article></body></html>"
        extractor = SimpleNamespace(extract=Mock(return_value="Article body"))
        _ = self.xberg_double("Unused")

        with (
            patch.object(adapter, "trafilatura", extractor, create=True),
            patch.object(adapter, "xberg_extract", Mock()),
            patch.object(adapter, "ExtractInput", Mock()),
            patch.object(adapter, "ExtractionConfig", Mock()),
        ):
            content = await self.fetch(
                html, "text/html; charset=utf-8", include_raw=True
            )

        self.assertEqual(content["text"], "Article body")
        self.assertEqual(content["raw"], html.decode("utf-8"))
        extractor.extract.assert_called_once_with(
            html.decode("utf-8"),
            url="https://example.test/page",
            include_comments=False,
        )

    async def test_non_html_document_uses_xberg_convert_stream(self):
        document = b"%PDF-1.7 test document"
        extractor = Mock()
        _, xberg_result = self.xberg_double("# Converted document")
        xberg_mock = Mock(return_value=xberg_result)

        with (
            patch.object(adapter, "trafilatura", extractor, create=True),
            patch.object(adapter, "xberg_extract", xberg_mock),
            patch.object(adapter, "ExtractInput", Mock()),
            patch.object(adapter, "ExtractionConfig", Mock()),
        ):
            content = await self.fetch(document, "application/pdf")

        self.assertEqual(content["text"], "# Converted document")
        self.assertEqual(content["raw"], "")
        extractor.extract.assert_not_called()
        xberg_mock.assert_called_once()

    async def test_html_falls_back_to_xberg(self):
        html = b"<html><body><h1>Fallback</h1></body></html>"
        extractor = SimpleNamespace(extract=Mock(return_value=None))
        _, xberg_result = self.xberg_double("# Fallback")
        xberg_mock = Mock(return_value=xberg_result)

        with (
            patch.object(adapter, "trafilatura", extractor, create=True),
            patch.object(adapter, "xberg_extract", xberg_mock),
            patch.object(adapter, "ExtractInput", Mock()),
            patch.object(adapter, "ExtractionConfig", Mock()),
        ):
            content = await self.fetch(html, "text/html")

        self.assertEqual(content["text"], "# Fallback")
        xberg_mock.assert_called_once()

    async def test_beautifulsoup_remains_final_html_fallback(self):
        html = (
            b"<html><body><script>ignore()</script><nav>Menu</nav>"
            b"<main>Main article text</main></body></html>"
        )

        with (
            patch.object(adapter, "trafilatura", None, create=True),
            patch.object(adapter, "xberg_extract", None),
        ):
            content = await self.fetch(html, "text/html")

        self.assertEqual(content["text"], "Main article text")

    async def test_extracted_text_is_truncated(self):
        html = b"<html><body>Article body</body></html>"
        extractor = SimpleNamespace(extract=Mock(return_value="Article body"))

        with (
            patch.object(adapter, "trafilatura", extractor, create=True),
            patch.object(adapter, "xberg_extract", None),
        ):
            content = await self.fetch(
                html, "text/html", content_length=4
            )

        self.assertEqual(content["text"], "Arti...")


class SherpaOnnxASRTests(unittest.TestCase):
    """Tests for the _SherpaOnnxASR class, including video support."""

    def test_accepts_video_extensions(self):
        asr = adapter._SherpaOnnxASR()
        fake_si = type(
            "SI", (), {"mimetype": "video/mp4", "extension": ".mp4"}
        )()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_avi_extension(self):
        asr = adapter._SherpaOnnxASR()
        fake_si = type("SI", (), {"mimetype": "", "extension": ".avi"})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_mov_extension(self):
        asr = adapter._SherpaOnnxASR()
        fake_si = type("SI", (), {"mimetype": "", "extension": ".mov"})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_mkv_extension(self):
        asr = adapter._SherpaOnnxASR()
        fake_si = type("SI", (), {"mimetype": "", "extension": ".mkv"})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_webm_video_mimetype(self):
        asr = adapter._SherpaOnnxASR()
        fake_si = type("SI", (), {"mimetype": "video/webm", "extension": ""})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_quicktime_mimetype(self):
        asr = adapter._SherpaOnnxASR()
        fake_si = type("SI", (), {"mimetype": "video/quicktime", "extension": ""})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_rejects_text_mimetype(self):
        asr = adapter._SherpaOnnxASR()
        fake_si = type("SI", (), {"mimetype": "text/plain", "extension": ".txt"})()
        self.assertFalse(asr.accepts(None, fake_si))

    def test_sherpa_available_probes_without_importing(self):
        """The availability check locates the package without executing it."""
        sentinel = object()
        with patch("importlib.util.find_spec", return_value=sentinel):
            self.assertTrue(adapter._sherpa_available())

        with patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(adapter._sherpa_available())

        with patch("importlib.util.find_spec", side_effect=ImportError("boom")):
            self.assertFalse(adapter._sherpa_available())

    def test_find_model_files_globs_int8_layout(self):
        """A complete model directory resolves all four entry points."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                "encoder.int8.onnx",
                "encoder.int8.weights",
                "decoder.int8.onnx",
                "joiner.int8.onnx",
                "tokens.txt",
            ):
                Path(tmp, name).write_bytes(b"x")

            files = adapter._SherpaOnnxASR._find_model_files(tmp)

        self.assertIsNotNone(files)
        self.assertTrue(files["encoder"].endswith("encoder.int8.onnx"))
        self.assertTrue(files["decoder"].endswith("decoder.int8.onnx"))
        self.assertTrue(files["joiner"].endswith("joiner.int8.onnx"))
        self.assertTrue(files["tokens"].endswith("tokens.txt"))

    def test_find_model_files_returns_none_when_incomplete(self):
        """A missing file means the model must be downloaded first."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "encoder.int8.onnx").write_bytes(b"x")
            self.assertIsNone(adapter._SherpaOnnxASR._find_model_files(tmp))

        self.assertIsNone(
            adapter._SherpaOnnxASR._find_model_files("Z:/definitely/missing")
        )

    def test_load_audio_samples_downmixes_stereo(self):
        """Stereo PCM input is averaged into mono float32 samples."""
        import array as array_mod
        import os
        import tempfile
        import wave

        try:
            import soundfile  # noqa: F401
        except ImportError:
            self.skipTest("soundfile is not installed in this environment")

        left = [1000, -1000, 3000, -3000]
        right = [500, 500, -500, -500]

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "stereo.wav")
            with wave.open(path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                frames = array_mod.array(
                    "h",
                    [v for pair in zip(left, right) for v in pair],
                )
                wf.writeframes(frames.tobytes())

            samples, rate = adapter._SherpaOnnxASR._load_audio_samples(path)

        self.assertEqual(rate, 16000)
        # soundfile normalizes int16 PCM to float32 in [-1, 1]
        expected = [(l + r) / 2 / 32768.0 for l, r in zip(left, right)]
        self.assertEqual(samples.shape[0], len(expected))
        for got, want in zip(samples.tolist(), expected):
            self.assertAlmostEqual(got, want, places=4)

    @patch.object(adapter._SherpaOnnxASR, "_extract_audio_from_video")
    @patch.object(adapter._SherpaOnnxASR, "_load_audio_samples")
    @patch.object(adapter._SherpaOnnxASR, "_get_model")
    def test_transcribe_video_extracts_audio_first(
        self, mock_get_model, mock_load_samples, mock_extract_audio
    ):
        """Video transcription should call _extract_audio_from_video before transcribing."""
        import os
        import tempfile

        asr = adapter._SherpaOnnxASR()
        fake = _FakeRecognizer(text="Hello from video")
        mock_get_model.return_value = fake
        samples = [0.0] * 1600
        mock_load_samples.return_value = (samples, 16000)

        # Create a temp video file-like object
        video_stream = io.BytesIO(b"fake video bytes")

        # Mock _extract_audio_from_video to return a temp audio path
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio_path = tmp.name
        mock_extract_audio.return_value = audio_path

        try:
            result = asr.transcribe(
                video_stream,
                mimetype="video/mp4",
                extension=".mp4",
            )

            mock_extract_audio.assert_called_once()
            mock_get_model.assert_called_once()
            self.assertEqual(fake.stream.accepted, (16000, samples))
            self.assertEqual(result, "### Video Transcript:\nHello from video")
        finally:
            if os.path.exists(audio_path):
                os.unlink(audio_path)

    @patch.object(adapter._SherpaOnnxASR, "_load_audio_samples")
    @patch.object(adapter._SherpaOnnxASR, "_get_model")
    def test_transcribe_audio_still_works(self, mock_get_model, mock_load_samples):
        """Plain audio transcription should not call video extraction."""
        asr = adapter._SherpaOnnxASR()
        fake = _FakeRecognizer(text="Hello from audio")
        mock_get_model.return_value = fake
        mock_load_samples.return_value = ([0.0] * 1600, 16000)

        audio_stream = io.BytesIO(b"fake audio bytes")

        result = asr.transcribe(
            audio_stream,
            mimetype="audio/wav",
            extension=".wav",
        )

        mock_get_model.assert_called_once()
        # The stream is written to a temp .wav file because soundfile
        # reads file paths, not file-like objects.
        transcribed_path = mock_load_samples.call_args.args[0]
        self.assertTrue(str(transcribed_path).endswith('.wav'))
        self.assertEqual(result, "### Audio Transcript:\nHello from audio")

    @unittest.skipIf(
        adapter._SherpaOnnxASR._find_model_files(
            adapter._SherpaOnnxASR().BUNDLED_MODEL_DIR
        ) is None,
        "sherpa-onnx ASR model is not downloaded",
    )
    def test_live_transcription_with_bundled_model(self):
        """End-to-end transcription through the real recognizer."""
        import array as array_mod
        import math
        import os
        import tempfile
        import wave

        asr = adapter._SherpaOnnxASR()
        sample_rate = 16000
        # One second of 440Hz sine (a tone, not speech: either result is OK)
        samples = array_mod.array(
            "h",
            [
                int(12000 * math.sin(2 * math.pi * 440 * i / sample_rate))
                for i in range(sample_rate)
            ],
        )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = tmp.name
        try:
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(samples.tobytes())
            with open(path, "rb") as f:
                result = asr.transcribe(
                    io.BytesIO(f.read()),
                    mimetype="audio/wav",
                    extension=".wav",
                )
        finally:
            os.unlink(path)

        self.assertTrue(
            result.startswith("### Audio Transcript:")
            or result == "[No speech detected]",
            f"unexpected transcription result: {result!r}",
        )


def _live_diar_assets_ready():
    """True when the ASR + diarization models and 2-speaker wav exist."""
    asr_cls = adapter._SherpaOnnxASR
    root = Path(__file__).resolve().parents[1]
    try:
        return (
            asr_cls._find_model_files(asr_cls().BUNDLED_MODEL_DIR) is not None
            and asr_cls._find_diar_model_files(
                asr_cls().BUNDLED_DIARIZE_SEGMENTATION_DIR
            ) is not None
            and asr_cls._find_diar_embedding_file(
                asr_cls().BUNDLED_DIARIZE_EMBEDDING_DIR
            ) is not None
            and (root / ".tmp" / "1-two-speakers-en.wav").is_file()
        )
    except Exception:
        return False


_LIVE_DIAR_READY = _live_diar_assets_ready()


class DiarizationTests(unittest.TestCase):
    """Speaker diarization: gating, alignment, and output format."""

    DIAR_ENV_KEYS = (
        "SHERPA_ASR_DIARIZE",
        "SHERPA_ASR_NUM_SPEAKERS",
        "SHERPA_ASR_DIARIZE_SEGMENTATION_MODEL",
        "SHERPA_ASR_DIARIZE_EMBEDDING_MODEL",
    )

    def _clear_diar_env(self):
        """Return a patch.dict context with diarization env vars removed."""
        import os

        env = {
            key: value
            for key, value in os.environ.items()
            if key not in self.DIAR_ENV_KEYS
        }
        return patch.dict(os.environ, env, clear=True)

    # ------------------------------------------------------------ gating

    def _make_asr_instance(self, seg_exists=True, emb_exists=True):
        """Create a minimal _SherpaOnnxASR instance for testing.

        Uses temporary directories with/without dummy model files
        to simulate presence/absence of diarization models.
        """
        import tempfile
        import os
        asr = adapter._SherpaOnnxASR()
        # Use temp dirs for the model directories
        seg_dir = tempfile.mkdtemp(prefix="diar_seg_")
        emb_dir = tempfile.mkdtemp(prefix="diar_emb_")
        asr._diar_segmentation_dir = seg_dir
        asr._diar_embedding_dir = emb_dir
        if seg_exists:
            # Create a dummy model file
            open(os.path.join(seg_dir, "model.onnx"), "wb").close()
        if emb_exists:
            open(os.path.join(emb_dir, "campplus_cn_en_common_200k.onnx"), "wb").close()
        return asr

    def test_diarization_env_gate_values(self):
        import os
        # Test with NO models available -> should default to False
        asr = self._make_asr_instance(seg_exists=False, emb_exists=False)
        with self._clear_diar_env():
            self.assertFalse(asr._diarization_requested())
            # Opt-in via env should still work
            for value in ("1", "true", "YES", "on"):
                with patch.dict(os.environ, {"SHERPA_ASR_DIARIZE": value}):
                    self.assertTrue(asr._diarization_requested(), value)
            # Opt-out via env
            for value in ("0", "no", "", "off"):
                with patch.dict(os.environ, {"SHERPA_ASR_DIARIZE": value}):
                    self.assertFalse(asr._diarization_requested(), value)
        # Test with models available -> should default to True (opt-out)
        asr = self._make_asr_instance(seg_exists=True, emb_exists=True)
        with self._clear_diar_env():
            self.assertTrue(asr._diarization_requested())
            # Opt-out via env should still work
            for value in ("0", "false", "no", "off"):
                with patch.dict(os.environ, {"SHERPA_ASR_DIARIZE": value}):
                    self.assertFalse(asr._diarization_requested(), value)
            # Explicit opt-in via env still works
            for value in ("1", "true", "yes", "on"):
                with patch.dict(os.environ, {"SHERPA_ASR_DIARIZE": value}):
                    self.assertTrue(asr._diarization_requested(), value)

    def test_diarize_kwarg_overrides_env(self):
        import os
        asr = self._make_asr_instance(seg_exists=True, emb_exists=True)
        with self._clear_diar_env():
            # Explicit kwarg False overrides everything
            self.assertFalse(asr._diarization_requested(diarize=False))
            with patch.dict(os.environ, {"SHERPA_ASR_DIARIZE": "1"}):
                self.assertFalse(asr._diarization_requested(diarize=False))
                self.assertTrue(asr._diarization_requested(diarize=True))
            # Explicit kwarg True overrides opt-out env
            with patch.dict(os.environ, {"SHERPA_ASR_DIARIZE": "0"}):
                self.assertTrue(asr._diarization_requested(diarize=True))
                self.assertFalse(asr._diarization_requested(diarize=False))

    def test_env_num_speakers_values(self):
        import os

        parse = adapter._SherpaOnnxASR._env_num_speakers
        with self._clear_diar_env():
            self.assertIsNone(parse())
            with patch.dict(os.environ, {"SHERPA_ASR_NUM_SPEAKERS": "3"}):
                self.assertEqual(parse(), 3)
            with patch.dict(os.environ, {"SHERPA_ASR_NUM_SPEAKERS": "0"}):
                self.assertEqual(parse(), 1)
            with patch.dict(os.environ, {"SHERPA_ASR_NUM_SPEAKERS": "abc"}):
                self.assertIsNone(parse())

    # ------------------------------------------------------- pure logic

    def test_speaker_for_time_nearest_segment(self):
        segments = [(0.0, 2.0, 0), (4.0, 6.0, 1)]
        pick = adapter._SherpaOnnxASR._speaker_for_time
        self.assertEqual(pick(1.0, segments), 0)
        self.assertEqual(pick(5.0, segments), 1)
        self.assertEqual(pick(2.5, segments), 0)
        self.assertEqual(pick(3.0, segments), 0)  # tie keeps the first
        self.assertEqual(pick(3.5, segments), 1)
        self.assertEqual(pick(-1.0, segments), 0)

    def test_join_tokens_rebuilds_words(self):
        join = adapter._SherpaOnnxASR._join_tokens
        self.assertEqual(join([" A", " pen", "cil", " best", "."]), "A pencil best.")
        self.assertEqual(join(["<|en|>", " A", "<|pad|>", " b"]), "A b")
        self.assertEqual(join(["\u2581A", "\u2581pencil"]), "A pencil")
        self.assertEqual(join(["  "]), "")
        self.assertEqual(join([]), "")

    def test_build_speaker_turns_merges_consecutive_same_speaker(self):
        segments = [(1.0, 2.0, 0), (2.5, 3.0, 0), (4.0, 5.0, 1)]
        tokens = [" A", " b", " c", " D", " e"]
        timestamps = [1.1, 1.4, 2.6, 4.1, 4.4]
        turns = adapter._SherpaOnnxASR._build_speaker_turns(
            segments, tokens, timestamps
        )
        self.assertEqual(
            turns,
            [(1.0, 3.0, 0, "A b c"), (4.0, 5.0, 1, "D e")],
        )

    def test_build_speaker_turns_punctuation_inherits_previous_speaker(self):
        segments = [(1.0, 2.0, 0), (4.0, 5.0, 1)]
        tokens = [" Hi", " there", ".", " Hello"]
        # the '.' timestamp lags well past the speaker change
        timestamps = [1.1, 1.8, 3.2, 4.1]
        turns = adapter._SherpaOnnxASR._build_speaker_turns(
            segments, tokens, timestamps
        )
        self.assertEqual(
            turns,
            [(1.0, 2.0, 0, "Hi there."), (4.0, 5.0, 1, "Hello")],
        )

    def test_build_speaker_turns_requires_aligned_timestamps(self):
        build = adapter._SherpaOnnxASR._build_speaker_turns
        self.assertEqual(build([], [" A"], [1.0]), [])
        self.assertEqual(build([(1.0, 2.0, 0)], [" A"], []), [])
        self.assertEqual(build([(1.0, 2.0, 0)], [" A", " b"], [1.0]), [])

    def test_format_timestamp_units(self):
        fmt = adapter._SherpaOnnxASR._format_timestamp
        self.assertEqual(fmt(0), "00:00")
        self.assertEqual(fmt(65), "01:05")
        self.assertEqual(fmt(3600), "1:00:00")
        self.assertEqual(fmt(-3), "00:00")

    # -------------------------------------------------- model discovery

    def test_find_diar_model_files_prefers_fp32(self):
        import tempfile

        find = adapter._SherpaOnnxASR._find_diar_model_files
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(find(tmp))
            int8 = Path(tmp) / "model.int8.onnx"
            int8.write_bytes(b"x")
            self.assertEqual(find(tmp), str(int8))
            fp32 = Path(tmp) / "model.onnx"
            fp32.write_bytes(b"x")
            self.assertEqual(find(tmp), str(fp32))
        self.assertIsNone(find("Z:/definitely/missing/dir"))

    def test_find_diar_embedding_file_prefers_exact_name(self):
        import tempfile

        find = adapter._SherpaOnnxASR._find_diar_embedding_file
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(find(tmp))
            other = Path(tmp) / "wespeaker_en_voxceleb_CAM++.onnx"
            other.write_bytes(b"x")
            self.assertEqual(find(tmp), str(other))
            exact = Path(tmp) / adapter.SHERPA_DIARIZE_EMBEDDING_FILE
            exact.write_bytes(b"x")
            self.assertEqual(find(tmp), str(exact))
        self.assertIsNone(find("Z:/definitely/missing/dir"))

    @patch.object(
        adapter._SherpaOnnxASR,
        "_find_diar_model_files",
        return_value=None,
    )
    @patch.object(
        adapter._SherpaOnnxASR,
        "_find_diar_embedding_file",
        return_value=None,
    )
    def test_download_diar_models_requires_huggingface_hub(
        self, _mock_find_emb, _mock_find_seg
    ):
        asr = adapter._SherpaOnnxASR()
        with patch.dict(sys.modules, {"huggingface_hub": None}):
            with self.assertRaises(ImportError) as ctx:
                asr._download_diar_models()
        self.assertIn("huggingface-hub is not installed", str(ctx.exception))

    # ------------------------------------------------------- resampling

    def test_resample_for_diarization_passthrough_at_16k(self):
        asr = adapter._SherpaOnnxASR()
        samples = [0.1] * 16
        out, rate = asr._resample_for_diarization("unused.wav", samples, 16000)
        self.assertEqual(rate, 16000)
        self.assertEqual(out, samples)

    @patch.object(
        adapter._SherpaOnnxASR,
        "_convert_to_wav",
        return_value=False,
    )
    def test_resample_for_diarization_numpy_fallback(self, _mock_convert):
        asr = adapter._SherpaOnnxASR()
        samples = [0.25] * 8000  # one second at 8kHz
        out, rate = asr._resample_for_diarization("unused.wav", samples, 8000)
        self.assertEqual(rate, 16000)
        self.assertEqual(len(out), 16000)

    # ------------------------------------------------------ diarizer use

    def _fake_sherpa_module(self):
        import types

        module = types.ModuleType("sherpa_onnx")
        module.OfflineSpeakerSegmentationPyannoteModelConfig = Mock(
            name="PyannoteModelConfig"
        )
        module.OfflineSpeakerSegmentationModelConfig = Mock(
            name="SegmentationModelConfig"
        )
        module.OfflineSpeakerDiarizationConfig = Mock(name="DiarizationConfig")
        module.SpeakerEmbeddingExtractorConfig = Mock(name="EmbeddingConfig")
        module.FastClusteringConfig = Mock(name="FastClusteringConfig")
        module.OfflineSpeakerDiarization = Mock(name="OfflineSpeakerDiarization")
        return module

    def test_get_diarizer_builds_once_and_reconfigures(self):
        fake = self._fake_sherpa_module()
        asr = adapter._SherpaOnnxASR()
        with self._clear_diar_env(), patch.dict(
            sys.modules, {"sherpa_onnx": fake}
        ), patch.object(
            adapter._SherpaOnnxASR,
            "_resolve_diar_model_files",
            return_value=("seg.onnx", "emb.onnx"),
        ):
            first = asr._get_diarizer(num_speakers=3)
            fake.OfflineSpeakerDiarization.assert_called_once()
            kwargs = fake.FastClusteringConfig.call_args.kwargs
            self.assertEqual(kwargs.get("num_clusters"), 3)
            self.assertEqual(kwargs.get("threshold"), 0.5)
            second = asr._get_diarizer(num_speakers=3)
            self.assertIs(first, second)
            fake.OfflineSpeakerDiarization.assert_called_once()  # cached
            asr._get_diarizer()  # auto mode rebuilds the config
            self.assertEqual(
                fake.FastClusteringConfig.call_args.kwargs.get(
                    "num_clusters"
                ),
                -1,
            )
            first.set_config.assert_called_once()

    # ----------------------------------------------------- transcribe io

    @patch.object(adapter._SherpaOnnxASR, "_diarize_segments")
    @patch.object(adapter._SherpaOnnxASR, "_get_model")
    @patch.object(adapter._SherpaOnnxASR, "_load_audio_samples")
    def test_diarization_disabled_when_no_models(
        self, mock_load, mock_get_model, mock_diar_segments
    ):
        """Without diarization models, diarization is disabled by default."""
        import tempfile
        with self._clear_diar_env():
            asr = adapter._SherpaOnnxASR()
            # Ensure no diarization models are found by pointing to empty temp dirs
            seg_dir = tempfile.mkdtemp(prefix="diar_seg_empty_")
            emb_dir = tempfile.mkdtemp(prefix="diar_emb_empty_")
            asr._diar_segmentation_dir = seg_dir
            asr._diar_embedding_dir = emb_dir
            mock_load.return_value = ([0.0] * 16, 16000)
            mock_get_model.return_value = _FakeRecognizer(text="Hello there")
            out = asr._transcribe_file("dummy.wav")
            self.assertEqual(out, "### Audio Transcript:\nHello there")
            mock_diar_segments.assert_not_called()

    @patch.object(adapter._SherpaOnnxASR, "_diarize_segments")
    @patch.object(adapter._SherpaOnnxASR, "_get_model")
    @patch.object(adapter._SherpaOnnxASR, "_load_audio_samples")
    def test_diarized_transcript_format(
        self, mock_load, mock_get_model, mock_diar_segments
    ):
        with self._clear_diar_env():
            asr = adapter._SherpaOnnxASR()
            mock_load.return_value = ([0.0] * 16, 16000)
            mock_get_model.return_value = _FakeRecognizer(
                text="Hi there. Hello",
                tokens=[" Hi", " there", ".", " Hello"],
                timestamps=[1.1, 1.8, 3.2, 4.1],
            )
            mock_diar_segments.return_value = [(1.0, 2.0, 0), (4.0, 5.0, 1)]
            out = asr._transcribe_file("dummy.wav", diarize=True)
            self.assertEqual(
                out,
                "### Audio Transcript (diarized):\n"
                "[00:01 - 00:02] SPEAKER_0: Hi there.\n"
                "[00:04 - 00:05] SPEAKER_1: Hello",
            )

    @patch.object(adapter._SherpaOnnxASR, "_diarize_segments")
    @patch.object(adapter._SherpaOnnxASR, "_get_model")
    @patch.object(adapter._SherpaOnnxASR, "_load_audio_samples")
    def test_diarization_failure_keeps_transcript(
        self, mock_load, mock_get_model, mock_diar_segments
    ):
        with self._clear_diar_env():
            asr = adapter._SherpaOnnxASR()
            mock_load.return_value = ([0.0] * 16, 16000)
            mock_get_model.return_value = _FakeRecognizer(text="Hi there.")
            mock_diar_segments.side_effect = RuntimeError("boom")
            out = asr._transcribe_file("dummy.wav", diarize=True)
            self.assertTrue(out.startswith("### Audio Transcript:\nHi there."))
            self.assertIn("[Speaker diarization failed: boom]", out)

    @patch.object(adapter._SherpaOnnxASR, "_diarize_segments")
    @patch.object(adapter._SherpaOnnxASR, "_get_model")
    @patch.object(adapter._SherpaOnnxASR, "_load_audio_samples")
    def test_diarized_falls_back_to_timeline_without_timestamps(
        self, mock_load, mock_get_model, mock_diar_segments
    ):
        with self._clear_diar_env():
            asr = adapter._SherpaOnnxASR()
            mock_load.return_value = ([0.0] * 16, 16000)
            # No token timestamps available (e.g. non-TDT model)
            mock_get_model.return_value = _FakeRecognizer(text="Hi there.")
            mock_diar_segments.return_value = [(1.0, 2.0, 0), (4.0, 5.0, 1)]
            out = asr._transcribe_file("dummy.wav", diarize=True)
            self.assertIn("### Audio Transcript:\nHi there.", out)
            self.assertIn("Speaker timeline:", out)
            self.assertIn("[00:01 - 00:02] SPEAKER_0", out)
            self.assertIn("[00:04 - 00:05] SPEAKER_1", out)

    @patch.object(adapter._SherpaOnnxASR, "_diarize_segments")
    @patch.object(adapter._SherpaOnnxASR, "_get_model")
    @patch.object(adapter._SherpaOnnxASR, "_load_audio_samples")
    def test_no_speech_detected_skips_diarization(
        self, mock_load, mock_get_model, mock_diar_segments
    ):
        with self._clear_diar_env():
            asr = adapter._SherpaOnnxASR()
            mock_load.return_value = ([0.0] * 16, 16000)
            mock_get_model.return_value = _FakeRecognizer(text="")
            out = asr._transcribe_file("dummy.wav", diarize=True)
            self.assertEqual(out, "[No speech detected]")
            mock_diar_segments.assert_not_called()

    # ------------------------------------------------------- live check

    @unittest.skipIf(
        not _LIVE_DIAR_READY,
        "diarization models or 2-speaker test wav are not downloaded",
    )
    def test_live_diarization_with_bundled_models(self):
        """End-to-end diarized transcription of a real 2-speaker wav."""
        import os

        asr = adapter._SherpaOnnxASR()
        wav = (
            Path(__file__).resolve().parents[1]
            / ".tmp"
            / "1-two-speakers-en.wav"
        )
        with patch.dict(os.environ, {"SHERPA_ASR_DIARIZE": "1"}):
            with open(wav, "rb") as f:
                result = asr.transcribe(
                    io.BytesIO(f.read()),
                    mimetype="audio/wav",
                    extension=".wav",
                )
        self.assertIn("### Audio Transcript (diarized):", result)
        self.assertIn("SPEAKER_0:", result)
        self.assertIn("SPEAKER_1:", result)


class ModelConfigTests(unittest.TestCase):
    """CLI/env configuration of ASR + diarization model locations."""

    MODEL_ENV_KEYS = (
        "SHERPA_ASR_MODEL_REPO",
        "SHERPA_ASR_MODEL_DIR",
        "SHERPA_ASR_DIARIZE_SEGMENTATION_MODEL",
        "SHERPA_ASR_DIARIZE_SEGMENTATION_DIR",
        "SHERPA_ASR_DIARIZE_SEGMENTATION_REPO",
        "SHERPA_ASR_DIARIZE_SEGMENTATION_FILE",
        "SHERPA_ASR_DIARIZE_EMBEDDING_MODEL",
        "SHERPA_ASR_DIARIZE_EMBEDDING_DIR",
        "SHERPA_ASR_DIARIZE_EMBEDDING_REPO",
        "SHERPA_ASR_DIARIZE_EMBEDDING_FILE",
    )

    def _clear_model_env(self):
        """Return a patch.dict context with all model env vars removed."""
        import os

        env = {
            key: value
            for key, value in os.environ.items()
            if key not in self.MODEL_ENV_KEYS
        }
        return patch.dict(os.environ, env, clear=True)

    def test_asr_repo_accessor_uses_env_override(self):
        import os

        with self._clear_model_env():
            self.assertEqual(
                adapter._asr_model_repo(), adapter.SHERPA_ASR_MODEL_REPO
            )
            with patch.dict(
                os.environ, {"SHERPA_ASR_MODEL_REPO": "owner/custom-asr"}
            ):
                self.assertEqual(adapter._asr_model_repo(), "owner/custom-asr")

    def test_asr_dir_resolution_precedence(self):
        import os

        with self._clear_model_env():
            asr = adapter._SherpaOnnxASR()
            self.assertEqual(asr._model_dir, asr.BUNDLED_MODEL_DIR)
            with patch.dict(os.environ, {"SHERPA_ASR_MODEL_REPO": "owner/custom-asr"}):
                derived = adapter._SherpaOnnxASR()._model_dir
                self.assertTrue(
                    derived.replace("\\", "/").endswith(
                        "models/models--owner--custom-asr"
                    )
                )
                with patch.dict(
                    os.environ, {"SHERPA_ASR_MODEL_DIR": "F:/custom/asr"}
                ):
                    self.assertEqual(
                        adapter._SherpaOnnxASR()._model_dir, "F:/custom/asr"
                    )

    def test_bundled_dir_for_repo_derivation(self):
        derived = adapter._SherpaOnnxASR._bundled_dir_for_repo(
            "owner/name"
        )
        self.assertTrue(
            derived.replace("\\", "/").endswith("models/models--owner--name")
        )

    def test_diar_repo_and_file_accessors(self):
        import os

        with self._clear_model_env():
            self.assertEqual(
                adapter._diar_segmentation_repo(),
                adapter.SHERPA_DIARIZE_SEGMENTATION_REPO,
            )
            self.assertEqual(
                adapter._diar_segmentation_file(),
                adapter.SHERPA_DIARIZE_SEGMENTATION_FILE,
            )
            self.assertEqual(
                adapter._diar_embedding_repo(),
                adapter.SHERPA_DIARIZE_EMBEDDING_REPO,
            )
            self.assertEqual(
                adapter._diar_embedding_file(),
                adapter.SHERPA_DIARIZE_EMBEDDING_FILE,
            )
            with patch.dict(
                os.environ,
                {
                    "SHERPA_ASR_DIARIZE_SEGMENTATION_REPO": "owner/seg",
                    "SHERPA_ASR_DIARIZE_SEGMENTATION_FILE": "custom-seg.onnx",
                    "SHERPA_ASR_DIARIZE_EMBEDDING_REPO": "owner/emb",
                    "SHERPA_ASR_DIARIZE_EMBEDDING_FILE": "custom-emb.onnx",
                },
            ):
                self.assertEqual(adapter._diar_segmentation_repo(), "owner/seg")
                self.assertEqual(
                    adapter._diar_segmentation_file(), "custom-seg.onnx"
                )
                self.assertEqual(adapter._diar_embedding_repo(), "owner/emb")
                self.assertEqual(
                    adapter._diar_embedding_file(), "custom-emb.onnx"
                )

    def test_diar_dir_resolution_precedence(self):
        import os

        with self._clear_model_env():
            cls = adapter._SherpaOnnxASR
            asr = cls()
            self.assertEqual(
                asr._diar_segmentation_dir, cls.BUNDLED_DIARIZE_SEGMENTATION_DIR
            )
            self.assertEqual(
                asr._diar_embedding_dir, cls.BUNDLED_DIARIZE_EMBEDDING_DIR
            )
            with patch.dict(
                os.environ,
                {"SHERPA_ASR_DIARIZE_EMBEDDING_REPO": "owner/custom-emb"},
            ):
                asr2 = cls()
                self.assertTrue(
                    asr2._diar_embedding_dir.replace("\\", "/").endswith(
                        "models/models--owner--custom-emb"
                    )
                )
                # the other model's dir is unaffected
                self.assertEqual(
                    asr2._diar_segmentation_dir,
                    cls.BUNDLED_DIARIZE_SEGMENTATION_DIR,
                )
                with patch.dict(
                    os.environ,
                    {"SHERPA_ASR_DIARIZE_EMBEDDING_DIR": "F:/custom/emb"},
                ):
                    self.assertEqual(
                        cls()._diar_embedding_dir, "F:/custom/emb"
                    )

    def test_find_diar_finders_prefer_env_file_name(self):
        import os
        import tempfile

        find_seg = adapter._SherpaOnnxASR._find_diar_model_files
        find_emb = adapter._SherpaOnnxASR._find_diar_embedding_file
        with self._clear_model_env():
            with tempfile.TemporaryDirectory() as tmp:
                seg = Path(tmp) / "custom-seg.onnx"
                seg.write_bytes(b"x")
                emb = Path(tmp) / "custom-emb.onnx"
                emb.write_bytes(b"x")
                with patch.dict(
                    os.environ,
                    {
                        "SHERPA_ASR_DIARIZE_SEGMENTATION_FILE": "custom-seg.onnx",
                        "SHERPA_ASR_DIARIZE_EMBEDDING_FILE": "custom-emb.onnx",
                    },
                ):
                    self.assertEqual(find_seg(tmp), str(seg))
                    self.assertEqual(find_emb(tmp), str(emb))

    def test_download_asr_model_uses_env_repo_and_globs(self):
        import os
        import tempfile
        import types

        calls = []
        module = types.ModuleType("huggingface_hub")

        def fake_snapshot_download(**kwargs):
            calls.append(kwargs)

        module.snapshot_download = fake_snapshot_download
        files = {
            "encoder": "e",
            "decoder": "d",
            "joiner": "j",
            "tokens": "t",
        }
        with self._clear_model_env():
            with tempfile.TemporaryDirectory() as tmp:
                asr = adapter._SherpaOnnxASR()
                asr._model_dir = str(Path(tmp) / "asr-model")
                with patch.dict(
                    sys.modules, {"huggingface_hub": module}
                ), patch.object(
                    adapter._SherpaOnnxASR,
                    "_find_model_files",
                    side_effect=[files],
                ), patch.dict(
                    os.environ, {"SHERPA_ASR_MODEL_REPO": "owner/custom-asr"},
                ):
                    result = asr._download_model_files()
                self.assertEqual(result, files)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["repo_id"], "owner/custom-asr")
                self.assertEqual(
                    calls[0]["allow_patterns"],
                    [
                        "encoder*.onnx",
                        "encoder*.onnx.data",
                        "encoder*.weights",
                        "decoder*.onnx",
                        "joiner*.onnx",
                        "tokens.txt",
                        "bpe.model",
                        "bpe.vocab",
                    ],
                )
                self.assertEqual(calls[0]["local_dir"], asr._model_dir)

    def test_download_diar_models_uses_env_repo_and_file(self):
        import os
        import tempfile
        import types

        calls = []
        module = types.ModuleType("huggingface_hub")

        def fake_snapshot_download(**kwargs):
            calls.append(kwargs)

        module.snapshot_download = fake_snapshot_download
        with self._clear_model_env():
            with tempfile.TemporaryDirectory() as tmp:
                asr = adapter._SherpaOnnxASR()
                asr._diar_segmentation_dir = str(Path(tmp) / "seg")
                asr._diar_embedding_dir = str(Path(tmp) / "emb")
                with patch.dict(
                    sys.modules, {"huggingface_hub": module}
                ), patch.object(
                    adapter,
                    "ensure_sherpa_embedding_metadata",
                ) as ensure_mock, patch.object(
                    adapter._SherpaOnnxASR,
                    "_find_diar_model_files",
                    side_effect=[None, "seg.onnx"],
                ), patch.object(
                    adapter._SherpaOnnxASR,
                    "_find_diar_embedding_file",
                    side_effect=[None, "emb.onnx"],
                ), patch.dict(
                    os.environ,
                    {
                        "SHERPA_ASR_DIARIZE_SEGMENTATION_REPO": "owner/seg",
                        "SHERPA_ASR_DIARIZE_SEGMENTATION_FILE": "seg.onnx",
                        "SHERPA_ASR_DIARIZE_EMBEDDING_REPO": "owner/emb",
                        "SHERPA_ASR_DIARIZE_EMBEDDING_FILE": "emb.onnx",
                    },
                ):
                    result = asr._download_diar_models()
                self.assertEqual(result, ("seg.onnx", "emb.onnx"))
                ensure_mock.assert_called_once_with("emb.onnx")
                self.assertEqual(
                    calls,
                    [
                        {
                            "repo_id": "owner/seg",
                            "local_dir": str(Path(tmp) / "seg"),
                            "allow_patterns": ["seg.onnx"],
                        },
                        {
                            "repo_id": "owner/emb",
                            "local_dir": str(Path(tmp) / "emb"),
                            "allow_patterns": ["emb.onnx"],
                        },
                    ],
                )

    def test_resolve_diar_files_local_override_wins(self):
        import os

        with self._clear_model_env():
            asr = adapter._SherpaOnnxASR()
            with patch.object(
                adapter._SherpaOnnxASR,
                "_find_diar_model_files",
                return_value=None,
            ), patch.object(
                adapter._SherpaOnnxASR,
                "_find_diar_embedding_file",
                return_value=None,
            ), patch.object(
                adapter._SherpaOnnxASR,
                "_download_diar_models",
                return_value=("dl-seg.onnx", "dl-emb.onnx"),
            ):
                # both missing -> download both
                self.assertEqual(
                    asr._resolve_diar_model_files(),
                    ("dl-seg.onnx", "dl-emb.onnx"),
                )
                # a local embedding path skips that download
                with patch.dict(
                    os.environ,
                    {"SHERPA_ASR_DIARIZE_EMBEDDING_MODEL": "F:/local/emb.onnx"},
                ):
                    self.assertEqual(
                        asr._resolve_diar_model_files(),
                        ("dl-seg.onnx", "F:/local/emb.onnx"),
                    )


class ConvertWithXbergRoutingTests(IsolatedAsyncioTestCase):
    """Tests that _convert_with_xberg routes YouTube/Dailymotion URLs."""

    async def test_routes_youtube_url_to_transcript(self):
        with patch.object(
            adapter._YouTubeTranscript, "get_transcript"
        ) as mock_get:
            mock_get.return_value = "### YouTube Transcript:\nHello video"
            content = await adapter.SearXAdapter._convert_with_xberg(
                b"<html>...</html>",
                "text/html",
                "utf-8",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            )
        self.assertEqual(content, "### YouTube Transcript:\nHello video")
        mock_get.assert_called_once_with("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    async def test_routes_dailymotion_url_to_transcript(self):
        with patch.object(
            adapter._DailymotionTranscript, "get_transcript"
        ) as mock_get:
            mock_get.return_value = "### Dailymotion Transcript:\nHello video"
            content = await adapter.SearXAdapter._convert_with_xberg(
                b"<html>...</html>",
                "text/html",
                "utf-8",
                "https://www.dailymotion.com/video/x7k6j2k",
            )
        self.assertEqual(content, "### Dailymotion Transcript:\nHello video")
        mock_get.assert_called_once_with("https://www.dailymotion.com/video/x7k6j2k")

    async def test_non_platform_url_still_uses_xberg(self):
        document = b"%PDF-1.7 test document"
        _, xberg_result = self._xberg_double("# Converted document")
        xberg_mock = Mock(return_value=xberg_result)

        with (
            patch.object(adapter, "xberg_extract", xberg_mock),
            patch.object(adapter, "ExtractInput", Mock()),
            patch.object(adapter, "ExtractionConfig", Mock()),
        ):
            content = await adapter.SearXAdapter._convert_with_xberg(
                document, "application/pdf", "utf-8", "https://example.test/file.pdf"
            )

        self.assertEqual(content, "# Converted document")
        xberg_mock.assert_called_once()

    @staticmethod
    def _xberg_double(markdown):
        document = SimpleNamespace(content=markdown)
        result = SimpleNamespace(results=[document], errors=[], summary=None)
        return Mock(return_value=result), result


class YouTubeTranscriptTests(unittest.TestCase):
    """Tests for _YouTubeTranscript URL parsing and transcript retrieval."""

    def test_extract_video_id_watch_url(self):
        self.assertEqual(
            adapter._YouTubeTranscript.extract_video_id(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            ),
            "dQw4w9WgXcQ",
        )

    def test_extract_video_id_youtu_be(self):
        self.assertEqual(
            adapter._YouTubeTranscript.extract_video_id("https://youtu.be/dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )

    def test_extract_video_id_youtu_be_trailing_slash(self):
        self.assertEqual(
            adapter._YouTubeTranscript.extract_video_id("https://youtu.be/dQw4w9WgXcQ/"),
            "dQw4w9WgXcQ",
        )

    def test_extract_video_id_embed_with_extra_path(self):
        self.assertEqual(
            adapter._YouTubeTranscript.extract_video_id(
                "https://www.youtube.com/embed/dQw4w9WgXcQ/extra"
            ),
            "dQw4w9WgXcQ",
        )

    def test_extract_video_id_embed_url(self):
        self.assertEqual(
            adapter._YouTubeTranscript.extract_video_id(
                "https://www.youtube.com/embed/dQw4w9WgXcQ"
            ),
            "dQw4w9WgXcQ",
        )

    def test_extract_video_id_v_url(self):
        self.assertEqual(
            adapter._YouTubeTranscript.extract_video_id("https://www.youtube.com/v/dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )

    def test_extract_video_id_invalid(self):
        self.assertIsNone(
            adapter._YouTubeTranscript.extract_video_id(
                "https://example.com/not-youtube"
            )
        )

    def test_accepts_youtube_url(self):
        self.assertTrue(adapter._YouTubeTranscript().accepts("https://youtu.be/abc"))
        self.assertFalse(adapter._YouTubeTranscript().accepts("https://example.com"))

    @patch.object(adapter, "YouTubeTranscriptApi")
    def test_get_transcript_uses_api(self, mock_api):
        mock_api.get_transcript.return_value = [
            {"text": "Hello", "start": 0.0, "duration": 1.0},
            {"text": "world", "start": 1.0, "duration": 1.0},
        ]
        yt = adapter._YouTubeTranscript()
        result = yt.get_transcript(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        )
        self.assertEqual(result, "### YouTube Transcript:\nHello world")
        mock_api.get_transcript.assert_called_once_with("dQw4w9WgXcQ", languages=None)

    @patch.object(adapter, "YouTubeTranscriptApi")
    def test_get_transcript_with_language(self, mock_api):
        mock_api.get_transcript.return_value = [{"text": "Bonjour"}]
        yt = adapter._YouTubeTranscript()
        result = yt.get_transcript(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ", language="fr"
        )
        self.assertEqual(result, "### YouTube Transcript:\nBonjour")
        mock_api.get_transcript.assert_called_once_with("dQw4w9WgXcQ", languages=["fr"])

    @patch.object(adapter, "YouTubeTranscriptApi")
    def test_get_transcript_api_failure_returns_unavailable(self, mock_api):
        mock_api.get_transcript.side_effect = Exception("no transcript")
        with patch.object(adapter, "yt_dlp", None):
            yt = adapter._YouTubeTranscript()
            result = yt.get_transcript(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            )
            self.assertEqual(result, "[YouTube transcript unavailable]")

    def test_get_transcript_falls_back_to_yt_dlp(self):
        with patch.object(adapter, "YouTubeTranscriptApi") as mock_api, \
             patch.object(adapter, "yt_dlp", Mock()), \
             patch.object(adapter, "_sherpa_available", return_value=True), \
             patch.object(adapter._YouTubeTranscript, "_transcribe_via_yt_dlp") as mock_transcribe:
            mock_api.get_transcript.side_effect = Exception("no transcript")
            mock_transcribe.return_value = "### YouTube Transcript:\nFallback audio"
            yt = adapter._YouTubeTranscript()
            result = yt.get_transcript(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            )
        self.assertEqual(result, "### YouTube Transcript:\nFallback audio")
        mock_transcribe.assert_called_once_with(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ", None
        )


class DailymotionTranscriptTests(unittest.TestCase):
    """Tests for _DailymotionTranscript URL parsing and transcript retrieval."""

    def test_extract_video_id_video_url(self):
        self.assertEqual(
            adapter._DailymotionTranscript.extract_video_id(
                "https://www.dailymotion.com/video/x7k6j2k"
            ),
            "x7k6j2k",
        )

    def test_extract_video_id_dai_ly(self):
        self.assertEqual(
            adapter._DailymotionTranscript.extract_video_id("https://dai.ly/x7k6j2k"),
            "x7k6j2k",
        )

    def test_extract_video_id_invalid_dm(self):
        self.assertIsNone(
            adapter._DailymotionTranscript.extract_video_id(
                "https://example.com/not-dailymotion"
            )
        )

    def test_accepts_dailymotion_url(self):
        self.assertTrue(adapter._DailymotionTranscript().accepts("https://dai.ly/abc"))
        self.assertFalse(
            adapter._DailymotionTranscript().accepts("https://example.com")
        )

    @patch.object(adapter, "dailymotionx", None)
    @patch.object(adapter, "yt_dlp", None)
    def test_get_transcript_unavailable_when_no_deps(self):
        dm = adapter._DailymotionTranscript()
        result = dm.get_transcript(
            "https://www.dailymotion.com/video/x7k6j2k"
        )
        self.assertEqual(result, "[Dailymotion transcript unavailable]")

    def test_get_transcript_falls_back_to_dailymotionx(self):
        with patch.object(adapter, "dailymotionx", Mock()), \
             patch.object(adapter, "yt_dlp", Mock()), \
             patch.object(adapter, "_sherpa_available", return_value=True), \
             patch.object(adapter._DailymotionTranscript, "_transcribe_via_dailymotionx") as mock_transcribe:
            mock_transcribe.return_value = "### Dailymotion Transcript:\nFallback audio"
            dm = adapter._DailymotionTranscript()
            result = dm.get_transcript(
                "https://www.dailymotion.com/video/x7k6j2k"
            )
        self.assertEqual(result, "### Dailymotion Transcript:\nFallback audio")
        mock_transcribe.assert_called_once_with(
            "https://www.dailymotion.com/video/x7k6j2k", None
        )

    def test_get_transcript_prepends_title(self):
        with patch.object(adapter, "dailymotionx", Mock()), \
             patch.object(adapter, "yt_dlp", Mock()), \
             patch.object(adapter, "_sherpa_available", return_value=True), \
             patch.object(adapter._DailymotionTranscript, "_transcribe_via_dailymotionx") as mock_transcribe, \
             patch.object(adapter._DailymotionTranscript, "_fetch_title") as mock_title:
            mock_title.return_value = "My Video"
            mock_transcribe.return_value = "### Audio Transcript:\nHello video"
            dm = adapter._DailymotionTranscript()
            result = dm.get_transcript(
                "https://www.dailymotion.com/video/x7k6j2k"
            )
        self.assertEqual(
            result,
            "### Dailymotion Transcript: My Video\n\n### Audio Transcript:\nHello video",
        )
        mock_title.assert_called_once_with("x7k6j2k")
        mock_transcribe.assert_called_once_with(
            "https://www.dailymotion.com/video/x7k6j2k", None
        )


class AsrModelKindTests(unittest.TestCase):
    """Model-kind (backend) resolution and Cohere file discovery."""

    def test_default_kind_is_transducer(self):
        import os

        with patch.dict(os.environ):
            os.environ.pop("SHERPA_ASR_MODEL_TYPE", None)
            os.environ.pop("SHERPA_ASR_MODEL_REPO", None)
            self.assertEqual(adapter._asr_model_type(), "transducer")

    def test_xasr_repo_detects_transducer(self):
        import os

        with patch.dict(os.environ):
            os.environ.pop("SHERPA_ASR_MODEL_TYPE", None)
            os.environ["SHERPA_ASR_MODEL_REPO"] = (
                "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-"
                "zh-en-punct-int8-2026-06-03"
            )
            self.assertEqual(adapter._asr_model_type(), "transducer")

    def test_cohere_repo_detects_cohere_transcribe(self):
        import os

        with patch.dict(os.environ):
            os.environ.pop("SHERPA_ASR_MODEL_TYPE", None)
            os.environ["SHERPA_ASR_MODEL_REPO"] = (
                "csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano"
            )
            self.assertEqual(adapter._asr_model_type(), "cohere_transcribe")

    def test_parakeet_ultra_repo_detects_nemo_transducer(self):
        import os

        with patch.dict(os.environ):
            os.environ.pop("SHERPA_ASR_MODEL_TYPE", None)
            os.environ["SHERPA_ASR_MODEL_REPO"] = (
                "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8"
            )
            self.assertEqual(adapter._asr_model_type(), "nemo_transducer")

    def test_explicit_model_type_overrides_repo_inference(self):
        import os

        with patch.dict(os.environ):
            os.environ["SHERPA_ASR_MODEL_REPO"] = (
                "csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano"
            )
            os.environ["SHERPA_ASR_MODEL_TYPE"] = "transducer"
            self.assertEqual(adapter._asr_model_type(), "transducer")

    def test_invalid_model_type_raises_value_error(self):
        import os

        with patch.dict(os.environ):
            os.environ["SHERPA_ASR_MODEL_TYPE"] = "bogus"
            with self.assertRaises(ValueError):
                adapter._asr_model_type()

    def test_find_model_files_cohere_layout(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                "cohere-encoder.int8.onnx",
                "cohere-decoder.int8.onnx",
                "tokens.txt",
            ):
                Path(tmp, name).write_bytes(b"x")

            files = adapter._SherpaOnnxASR._find_model_files(
                tmp, "cohere_transcribe"
            )

        self.assertIsNotNone(files)
        self.assertTrue(files["encoder"].endswith("cohere-encoder.int8.onnx"))
        self.assertTrue(files["decoder"].endswith("cohere-decoder.int8.onnx"))
        self.assertTrue(files["tokens"].endswith("tokens.txt"))
        self.assertNotIn("joiner", files)

    def test_find_model_files_cohere_requires_decoder(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "cohere-encoder.int8.onnx").write_bytes(b"x")
            Path(tmp, "tokens.txt").write_bytes(b"x")
            self.assertIsNone(
                adapter._SherpaOnnxASR._find_model_files(
                    tmp, "cohere_transcribe"
                )
            )

    def test_find_model_files_xasr_epoch_filenames(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                "encoder-epoch-99-avg-1.int8.onnx",
                "decoder-epoch-99-avg-1.onnx",
                "joiner-epoch-99-avg-1.int8.onnx",
                "tokens.txt",
            ):
                Path(tmp, name).write_bytes(b"x")

            files = adapter._SherpaOnnxASR._find_model_files(tmp, "transducer")

        self.assertIsNotNone(files)
        self.assertTrue(files["encoder"].endswith("encoder-epoch-99-avg-1.int8.onnx"))
        self.assertTrue(files["decoder"].endswith("decoder-epoch-99-avg-1.onnx"))
        self.assertTrue(files["joiner"].endswith("joiner-epoch-99-avg-1.int8.onnx"))

if __name__ == "__main__":
    unittest.main()
