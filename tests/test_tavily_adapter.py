"""Regression tests for the Tavily adapter and its content extraction."""

import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import tavily.adapter as adapter  # noqa: E402


class _FakeStream:
    """Minimal sherpa-onnx OfflineStream stand-in."""

    def __init__(self):
        self.accepted = None
        self.result = SimpleNamespace(text="")

    def accept_waveform(self, sample_rate, samples):
        self.accepted = (sample_rate, samples)


class _FakeRecognizer:
    """Minimal sherpa-onnx OfflineRecognizer stand-in."""

    def __init__(self, text=""):
        self.stream = _FakeStream()
        self._text = text
        self.decoded = 0

    def create_stream(self):
        return self.stream

    def decode_stream(self, stream):
        self.decoded += 1
        stream.result = SimpleNamespace(text=self._text)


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


class TavilyAdapterImportTests(unittest.TestCase):
    def test_aiohttp_is_bound_for_annotations_and_runtime_use(self):
        self.assertIs(adapter.aiohttp, aiohttp)


class CrawledContentTests(IsolatedAsyncioTestCase):
    @staticmethod
    async def fetch(body, content_type, include_raw=False, content_length=2500):
        session = FakeSession(FakeResponse(body, content_type))
        return await adapter.TavilyAdapter._fetch_raw_content(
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


class ConvertWithXbergRoutingTests(IsolatedAsyncioTestCase):
    """Tests that _convert_with_xberg routes YouTube/Dailymotion URLs."""

    async def test_routes_youtube_url_to_transcript(self):
        with patch.object(
            adapter._YouTubeTranscript, "get_transcript"
        ) as mock_get:
            mock_get.return_value = "### YouTube Transcript:\nHello video"
            content = await adapter.TavilyAdapter._convert_with_xberg(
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
            content = await adapter.TavilyAdapter._convert_with_xberg(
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
            content = await adapter.TavilyAdapter._convert_with_xberg(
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


if __name__ == "__main__":
    unittest.main()
