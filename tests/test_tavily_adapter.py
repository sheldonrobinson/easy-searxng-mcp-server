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


class NemoSpeechASRTests(unittest.TestCase):
    """Tests for the _NemoSpeechASR class, including video support."""

    def test_accepts_video_extensions(self):
        asr = adapter._NemoSpeechASR()
        fake_si = type(
            "SI", (), {"mimetype": "video/mp4", "extension": ".mp4"}
        )()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_avi_extension(self):
        asr = adapter._NemoSpeechASR()
        fake_si = type("SI", (), {"mimetype": "", "extension": ".avi"})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_mov_extension(self):
        asr = adapter._NemoSpeechASR()
        fake_si = type("SI", (), {"mimetype": "", "extension": ".mov"})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_mkv_extension(self):
        asr = adapter._NemoSpeechASR()
        fake_si = type("SI", (), {"mimetype": "", "extension": ".mkv"})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_webm_video_mimetype(self):
        asr = adapter._NemoSpeechASR()
        fake_si = type("SI", (), {"mimetype": "video/webm", "extension": ""})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_accepts_quicktime_mimetype(self):
        asr = adapter._NemoSpeechASR()
        fake_si = type("SI", (), {"mimetype": "video/quicktime", "extension": ""})()
        self.assertTrue(asr.accepts(None, fake_si))

    def test_rejects_text_mimetype(self):
        asr = adapter._NemoSpeechASR()
        fake_si = type("SI", (), {"mimetype": "text/plain", "extension": ".txt"})()
        self.assertFalse(asr.accepts(None, fake_si))

    @patch.object(adapter._NemoSpeechASR, "_extract_audio_from_video")
    @patch.object(adapter._NemoSpeechASR, "_get_model")
    def test_transcribe_video_extracts_audio_first(
        self, mock_get_model, mock_extract_audio
    ):
        """Video transcription should call _extract_audio_from_video before transcribing."""
        import tempfile
        import os

        asr = adapter._NemoSpeechASR()
        mock_get_model.return_value = mock_model = Mock()
        mock_model.transcribe.return_value = [
            SimpleNamespace(text="Hello from video")
        ]

        # Create a temp video file-like object
        video_body = b"fake video bytes"
        video_stream = io.BytesIO(video_body)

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
            mock_model.transcribe.assert_called_once_with(
                [audio_path],
                batch_size=1,
                return_hypotheses=False,
                language=None,
            )
            self.assertEqual(result, "### Video Transcript:\nHello from video")
        finally:
            if os.path.exists(audio_path):
                os.unlink(audio_path)

    @patch.object(adapter._NemoSpeechASR, "_get_model")
    def test_transcribe_audio_still_works(self, mock_get_model):
        """Plain audio transcription should not call video extraction."""
        asr = adapter._NemoSpeechASR()
        mock_get_model.return_value = mock_model = Mock()
        mock_model.transcribe.return_value = [
            SimpleNamespace(text="Hello from audio")
        ]

        audio_body = b"fake audio bytes"
        audio_stream = io.BytesIO(audio_body)

        result = asr.transcribe(
            audio_stream,
            mimetype="audio/wav",
            extension=".wav",
        )

        mock_get_model.assert_called_once()
        mock_model.transcribe.assert_called_once_with(
            [audio_stream],
            batch_size=1,
            return_hypotheses=False,
            language=None,
        )
        self.assertEqual(result, "### Audio Transcript:\nHello from audio")


if __name__ == "__main__":
    unittest.main()
