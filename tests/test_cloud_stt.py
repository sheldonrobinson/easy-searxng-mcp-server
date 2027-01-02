"""Tests for the cloud speech-to-text providers (common.cloud_stt)
and the adapter's cloud ASR plumbing (_CloudASR / _get_asr / _asr_available)."""

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import cloud_stt  # noqa: E402
import llm_search.adapter as adapter  # noqa: E402


def _env(**overrides):
    base = {
        "ASR_PROVIDER": "",
        "ASR_MODEL": "",
        "STT_TRANSCRIBE_URL": "",
        "STT_API_KEY": "",
        "OPENAI_API_KEY": "",
        "ELEVENLABS_API_KEY": "",
        "REWIND_API_KEY": "",
        "OPENROUTER_API_KEY": "",
        "OPENAI_BASE_URL": "",
        "SHERPA_ASR_DIARIZE": "",
    }
    base.update(overrides)
    return patch.dict(os.environ, base)


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else (
            json.dumps(payload) if payload is not None else ""
        )

    def json(self):
        if self._payload is None:
            raise ValueError("no json payload")
        return self._payload


class ProviderResolutionTests(unittest.TestCase):
    def test_provider_defaults_to_local(self):
        with _env():
            self.assertEqual(cloud_stt.asr_provider(), "local")

    def test_provider_blank_is_local(self):
        with _env(ASR_PROVIDER="   "):
            self.assertEqual(cloud_stt.asr_provider(), "local")

    def test_provider_known_values(self):
        for provider in (
            "local",
            "lite",
            "pro",
            "ultra",
            "openai",
            "elevenlabs",
            "rewind",
            "openrouter",
        ):
            with _env(ASR_PROVIDER=provider):
                self.assertEqual(cloud_stt.asr_provider(), provider)

    def test_provider_is_case_and_whitespace_tolerant(self):
        with _env(ASR_PROVIDER="  OpenAI "):
            self.assertEqual(cloud_stt.asr_provider(), "openai")
        with _env(ASR_PROVIDER=" Ultra "):
            self.assertEqual(cloud_stt.asr_provider(), "ultra")

    def test_provider_unknown_raises(self):
        with _env(ASR_PROVIDER="bogus"):
            with self.assertRaises(RuntimeError) as raised:
                cloud_stt.asr_provider()
        message = str(raised.exception)
        self.assertIn("bogus", message)
        for provider in (
            "local",
            "lite",
            "pro",
            "ultra",
            "openai",
            "elevenlabs",
            "rewind",
            "openrouter",
        ):
            self.assertIn(provider, message)


class SttUrlTests(unittest.TestCase):
    def test_openai_url_derived_from_base_url(self):
        with _env(OPENAI_BASE_URL="https://gateway.example.com/v1"):
            self.assertEqual(
                cloud_stt.stt_url("openai"),
                "https://gateway.example.com/v1/audio/transcriptions",
            )

    def test_openai_url_tolerates_trailing_slash(self):
        with _env(OPENAI_BASE_URL="https://gateway.example.com/v1/"):
            self.assertEqual(
                cloud_stt.stt_url("openai"),
                "https://gateway.example.com/v1/audio/transcriptions",
            )

    def test_openai_url_defaults_to_api_openai_com(self):
        with _env():
            self.assertEqual(
                cloud_stt.stt_url("openai"),
                "https://api.openai.com/v1/audio/transcriptions",
            )

    def test_elevenlabs_url_default(self):
        with _env():
            self.assertEqual(
                cloud_stt.stt_url("elevenlabs"),
                "https://api.elevenlabs.io/v1/speech-to-text",
            )

    def test_rewind_url_default(self):
        with _env():
            self.assertEqual(cloud_stt.stt_url("rewind"),
                             "https://api.rewind.ai/v1/stt/")

    def test_openrouter_url_default(self):
        with _env():
            self.assertEqual(
                cloud_stt.stt_url("openrouter"),
                "https://openrouter.ai/api/v1/audio/transcriptions",
            )

    def test_stt_transcribe_url_override_wins(self):
        with _env(
            OPENAI_BASE_URL="https://gateway.example.com/v1",
            STT_TRANSCRIBE_URL="https://custom.example.com/transcribe",
        ):
            self.assertEqual(
                cloud_stt.stt_url("openai"),
                "https://custom.example.com/transcribe",
            )


class SttUrlSentinelTests(unittest.TestCase):
    """Provider-name sentinel: ``STT_TRANSCRIBE_URL`` set to the active
    provider's own name selects that provider's default endpoint for that
    provider; a *different* provider's name is a configuration error, so a
    key never travels to the wrong endpoint."""

    def test_sentinel_resolves_to_default_for_each_provider(self):
        cases = {
            "openai": "https://api.openai.com/v1/audio/transcriptions",
            "elevenlabs": "https://api.elevenlabs.io/v1/speech-to-text",
            "rewind": "https://api.rewind.ai/v1/stt/",
            "openrouter": "https://openrouter.ai/api/v1/audio/transcriptions",
        }
        for provider, expected in cases.items():
            with self.subTest(provider=provider):
                with _env(STT_TRANSCRIBE_URL=provider):
                    self.assertEqual(cloud_stt.stt_url(provider), expected)

    def test_sentinel_is_case_and_whitespace_tolerant(self):
        with _env(STT_TRANSCRIBE_URL=" Rewind "):
            self.assertEqual(
                cloud_stt.stt_url("rewind"), "https://api.rewind.ai/v1/stt/"
            )

    def test_openai_sentinel_resolves_with_openai_base_url(self):
        with _env(
            STT_TRANSCRIBE_URL="openai",
            OPENAI_BASE_URL="https://gateway.example.com/v1/",
        ):
            self.assertEqual(
                cloud_stt.stt_url("openai"),
                "https://gateway.example.com/v1/audio/transcriptions",
            )

    def test_cross_provider_sentinel_raises(self):
        for provider in ("openai", "elevenlabs", "rewind", "openrouter"):
            for sentinel in ("openai", "elevenlabs", "rewind", "openrouter"):
                if sentinel == provider:
                    continue
                with self.subTest(provider=provider, sentinel=sentinel):
                    with _env(STT_TRANSCRIBE_URL=sentinel):
                        with self.assertRaises(RuntimeError) as raised:
                            cloud_stt.stt_url(provider)
                    self.assertIn("STT_TRANSCRIBE_URL", str(raised.exception))

    def test_openai_cross_provider_sentinel_raises_before_key_resolution(self):
        with _env(STT_TRANSCRIBE_URL="rewind", OPENAI_API_KEY="oai_key"):
            with self.assertRaises(RuntimeError):
                cloud_stt.stt_api_key("openai")

    def test_local_provider_rejects_stt_url(self):
        for provider in ("local", "lite", "pro", "ultra"):
            with self.subTest(provider=provider):
                with _env(STT_TRANSCRIBE_URL="openai"):
                    with self.assertRaises(RuntimeError):
                        cloud_stt.stt_url(provider)


class SttApiKeyTests(unittest.TestCase):
    def test_provider_keys_are_used(self):
        cases = (
            ("openai", "OPENAI_API_KEY", "oai_test_key"),
            ("elevenlabs", "ELEVENLABS_API_KEY", "el_test_key"),
            ("rewind", "REWIND_API_KEY", "rw_test_key"),
            ("openrouter", "OPENROUTER_API_KEY", "or_test_key"),
        )
        for provider, env_name, key in cases:
            with self.subTest(provider=provider):
                with _env(**{env_name: key}):
                    self.assertEqual(cloud_stt.stt_api_key(provider), key)

    def test_stt_api_key_override_wins_for_non_openai_providers(self):
        with _env(OPENAI_API_KEY="oai_test_key", STT_API_KEY="override_key"):
            for provider in ("elevenlabs", "rewind", "openrouter"):
                with self.subTest(provider=provider):
                    self.assertEqual(
                        cloud_stt.stt_api_key(provider), "override_key"
                    )

    def test_openai_default_endpoint_prefers_stt_api_key(self):
        # No custom URL: a separately set STT_API_KEY is used (separate
        # token for transcription); the OpenAI key is the fallback.
        with _env(OPENAI_API_KEY="oai_test_key", STT_API_KEY="override_key"):
            self.assertEqual(cloud_stt.stt_api_key("openai"), "override_key")

    def test_openai_default_endpoint_falls_back_to_openai_key(self):
        with _env(OPENAI_API_KEY="oai_test_key"):
            self.assertEqual(cloud_stt.stt_api_key("openai"), "oai_test_key")

    def test_openai_alias_url_is_not_a_custom_endpoint(self):
        # STT_TRANSCRIBE_URL=openai aliases the default transcription
        # endpoint; it is not a custom endpoint, so STT_API_KEY is optional
        # and the OpenAI key is accepted.
        with _env(STT_TRANSCRIBE_URL="openai", OPENAI_BASE_URL="https://gateway.example.com/v1/"):
            self.assertEqual(
                cloud_stt.stt_url("openai"),
                "https://gateway.example.com/v1/audio/transcriptions",
            )
        with _env(STT_TRANSCRIBE_URL="openai", STT_API_KEY="stt_key", OPENAI_API_KEY="oai_key"):
            self.assertEqual(cloud_stt.stt_api_key("openai"), "stt_key")
        with _env(STT_TRANSCRIBE_URL="openai", OPENAI_API_KEY="oai_key"):
            self.assertEqual(cloud_stt.stt_api_key("openai"), "oai_key")

    def test_openai_custom_url_requires_stt_api_key(self):
        # A custom endpoint must never receive the OpenAI key; STT_API_KEY
        # is required there.
        with _env(
            OPENAI_API_KEY="oai_test_key",
            STT_TRANSCRIBE_URL="https://stt.example.com/transcribe",
        ):
            with self.assertRaises(RuntimeError) as raised:
                cloud_stt.stt_api_key("openai")
        self.assertIn("STT_API_KEY", str(raised.exception))
        with _env(
            OPENAI_API_KEY="oai_test_key",
            STT_TRANSCRIBE_URL="https://stt.example.com/transcribe",
            STT_API_KEY="override_key",
        ):
            self.assertEqual(cloud_stt.stt_api_key("openai"), "override_key")

    def test_missing_key_raises_actionable_error(self):
        with _env():
            with self.assertRaises(RuntimeError) as raised:
                cloud_stt.stt_api_key("rewind")
        message = str(raised.exception)
        self.assertIn("REWIND_API_KEY", message)
        self.assertIn("ASR_PROVIDER", message)

    def test_no_cross_provider_fallback(self):
        # Only the OpenAI chat key is set; it must never be sent to the
        # other providers.
        with _env(OPENAI_API_KEY="oai_test_key"):
            for provider in ("elevenlabs", "rewind", "openrouter"):
                with self.subTest(provider=provider):
                    with self.assertRaises(RuntimeError):
                        cloud_stt.stt_api_key(provider)

    def test_stt_api_key_is_the_only_cross_cutting_override(self):
        with _env(STT_API_KEY="override_key"):
            for provider in ("elevenlabs", "rewind", "openrouter"):
                with self.subTest(provider=provider):
                    self.assertEqual(
                        cloud_stt.stt_api_key(provider), "override_key"
                    )


class SttModelTests(unittest.TestCase):
    def test_provider_defaults(self):
        with _env():
            self.assertEqual(cloud_stt.stt_model("openai"), "gpt-transcribe")
            self.assertEqual(cloud_stt.stt_model("elevenlabs"), "scribe_v2")
            self.assertEqual(cloud_stt.stt_model("rewind"), "")
            self.assertEqual(
                cloud_stt.stt_model("openrouter"),
                "fish-audio/transcribe-2-pro:free",
            )

    def test_asr_model_override(self):
        with _env(ASR_MODEL="custom-model-1"):
            self.assertEqual(cloud_stt.stt_model("openai"), "custom-model-1")

    def test_asr_model_blank_keeps_default(self):
        with _env(ASR_MODEL="   "):
            self.assertEqual(cloud_stt.stt_model("openai"), "gpt-transcribe")


class TranscribeAudioBytesTests(unittest.TestCase):
    def _post_recorder(self, response):
        calls = []

        def post(url, headers=None, files=None, data=None, json=None, timeout=None):
            calls.append(
                {
                    "url": url,
                    "headers": headers,
                    "files": files,
                    "data": data,
                    "json": json,
                    "timeout": timeout,
                }
            )
            return response

        return calls, post

    def test_openai_multipart_upload(self):
        response = _FakeResponse(200, {"text": "hello world"})
        calls, post = self._post_recorder(response)
        with _env(ASR_PROVIDER="openai", OPENAI_API_KEY="oai_test_key"):
            with patch.object(cloud_stt.requests, "post", post):
                result = cloud_stt.transcribe_audio_bytes(
                    b"audio-bytes", filename="speech.mp3", language="en"
                )
        self.assertEqual(result, "hello world")
        (call,) = calls
        self.assertEqual(
            call["url"], "https://api.openai.com/v1/audio/transcriptions"
        )
        self.assertEqual(
            call["headers"]["Authorization"], "Bearer oai_test_key"
        )
        filename, payload, mimetype = call["files"]["file"]
        self.assertEqual(filename, "speech.mp3")
        self.assertEqual(payload, b"audio-bytes")
        self.assertEqual(mimetype, "audio/mpeg")
        self.assertEqual(call["data"]["model"], "gpt-transcribe")
        self.assertEqual(call["data"]["language"], "en")
        self.assertIsNone(call["json"])

    def test_openai_respects_openai_base_url(self):
        response = _FakeResponse(200, {"text": "hi"})
        calls, post = self._post_recorder(response)
        with _env(
            ASR_PROVIDER="openai",
            OPENAI_API_KEY="oai_test_key",
            OPENAI_BASE_URL="https://gateway.example.com/v1/",
        ):
            with patch.object(cloud_stt.requests, "post", post):
                cloud_stt.transcribe_audio_bytes(b"x", filename="a.wav")
        self.assertEqual(
            calls[0]["url"],
            "https://gateway.example.com/v1/audio/transcriptions",
        )

    def test_openai_stt_transcribe_url_requires_stt_api_key(self):
        response = _FakeResponse(200, {"text": "hi"})
        calls, post = self._post_recorder(response)
        with _env(
            ASR_PROVIDER="openai",
            OPENAI_API_KEY="oai_test_key",
            OPENAI_BASE_URL="https://gateway.example.com/v1",
            STT_TRANSCRIBE_URL="https://stt.example.com/transcribe",
            STT_API_KEY="stt_override_key",
        ):
            with patch.object(cloud_stt.requests, "post", post):
                cloud_stt.transcribe_audio_bytes(b"x", filename="a.wav")
        (call,) = calls
        self.assertEqual(call["url"], "https://stt.example.com/transcribe")
        self.assertEqual(call["headers"]["Authorization"], "Bearer stt_override_key")

    def test_openai_stt_transcribe_url_without_stt_api_key_raises(self):
        response = _FakeResponse(200, {"text": "hi"})
        calls, post = self._post_recorder(response)
        with _env(
            ASR_PROVIDER="openai",
            OPENAI_API_KEY="oai_test_key",
            STT_TRANSCRIBE_URL="https://stt.example.com/transcribe",
        ):
            with patch.object(cloud_stt.requests, "post", post):
                with self.assertRaises(RuntimeError) as raised:
                    cloud_stt.transcribe_audio_bytes(b"x", filename="a.wav")
        self.assertIn("STT_API_KEY", str(raised.exception))
        self.assertEqual(calls, [])  # no request was sent

    def test_elevenlabs_multipart_upload(self):
        response = _FakeResponse(200, {"text": "scribe says hi"})
        calls, post = self._post_recorder(response)
        with _env(
            ASR_PROVIDER="elevenlabs", ELEVENLABS_API_KEY="el_test_key"
        ):
            with patch.object(cloud_stt.requests, "post", post):
                result = cloud_stt.transcribe_audio_bytes(
                    b"audio", filename="clip.wav", language="fr"
                )
        self.assertEqual(result, "scribe says hi")
        (call,) = calls
        self.assertEqual(
            call["url"], "https://api.elevenlabs.io/v1/speech-to-text"
        )
        self.assertEqual(call["headers"], {"xi-api-key": "el_test_key"})
        self.assertEqual(call["data"]["model_id"], "scribe_v2")
        self.assertEqual(call["data"]["language_code"], "fr")
        self.assertNotIn("Authorization", call["headers"])

    def test_rewind_multipart_upload_language_auto(self):
        response = _FakeResponse(200, {"transcript": "rewind text"})
        calls, post = self._post_recorder(response)
        with _env(ASR_PROVIDER="rewind", REWIND_API_KEY="rw_test_key"):
            with patch.object(cloud_stt.requests, "post", post):
                result = cloud_stt.transcribe_audio_bytes(
                    b"audio", filename="meeting.mp4"
                )
        self.assertEqual(result, "rewind text")
        (call,) = calls
        self.assertEqual(call["url"], "https://api.rewind.ai/v1/stt/")
        self.assertEqual(
            call["headers"]["Authorization"], "Bearer rw_test_key"
        )
        self.assertEqual(call["data"], {"language": "auto"})
        self.assertNotIn("model", call["data"])

    def test_rewind_language_passthrough(self):
        response = _FakeResponse(200, {"transcript": "hola"})
        calls, post = self._post_recorder(response)
        with _env(ASR_PROVIDER="rewind", REWIND_API_KEY="rw_test_key"):
            with patch.object(cloud_stt.requests, "post", post):
                cloud_stt.transcribe_audio_bytes(
                    b"audio", filename="a.wav", language="es"
                )
        self.assertEqual(calls[0]["data"], {"language": "es"})

    def test_openrouter_json_upload(self):
        response = _FakeResponse(200, {"text": "openrouter text"})
        calls, post = self._post_recorder(response)
        payload = b"\x00\x01\x02audio"
        with _env(ASR_PROVIDER="openrouter", OPENROUTER_API_KEY="or_test_key"):
            with patch.object(cloud_stt.requests, "post", post):
                result = cloud_stt.transcribe_audio_bytes(
                    payload, filename="note.wav"
                )
        self.assertEqual(result, "openrouter text")
        (call,) = calls
        self.assertEqual(
            call["url"],
            "https://openrouter.ai/api/v1/audio/transcriptions",
        )
        self.assertEqual(
            call["headers"]["Authorization"], "Bearer or_test_key"
        )
        self.assertEqual(call["headers"]["Content-Type"], "application/json")
        self.assertIsNone(call["files"])
        body = call["json"]
        self.assertEqual(body["model"], "fish-audio/transcribe-2-pro:free")
        self.assertEqual(
            body["input_audio"]["data"],
            base64.b64encode(payload).decode("ascii"),
        )
        self.assertEqual(body["input_audio"]["format"], "wav")

    def test_openrouter_format_follows_extension(self):
        response = _FakeResponse(200, {"text": "x"})
        calls, post = self._post_recorder(response)
        with _env(ASR_PROVIDER="openrouter", OPENROUTER_API_KEY="or_test_key"):
            with patch.object(cloud_stt.requests, "post", post):
                cloud_stt.transcribe_audio_bytes(b"x", filename="note.mp3")
        self.assertEqual(calls[0]["json"]["input_audio"]["format"], "mp3")

    def test_openrouter_model_override(self):
        response = _FakeResponse(200, {"text": "x"})
        calls, post = self._post_recorder(response)
        with _env(
            ASR_PROVIDER="openrouter",
            OPENROUTER_API_KEY="or_test_key",
            ASR_MODEL="fish-audio/transcribe-2-pro",
        ):
            with patch.object(cloud_stt.requests, "post", post):
                cloud_stt.transcribe_audio_bytes(b"x", filename="note.wav")
        self.assertEqual(
            calls[0]["json"]["model"], "fish-audio/transcribe-2-pro"
        )

    def test_http_error_raises_with_status_and_body(self):
        response = _FakeResponse(403, None, text="forbidden: bad key")
        calls, post = self._post_recorder(response)
        with _env(ASR_PROVIDER="openai", OPENAI_API_KEY="oai_test_key"):
            with patch.object(cloud_stt.requests, "post", post):
                with self.assertRaises(RuntimeError) as raised:
                    cloud_stt.transcribe_audio_bytes(b"x", filename="a.wav")
        message = str(raised.exception)
        self.assertIn("403", message)
        self.assertIn("forbidden", message)
        self.assertIn("openai", message)

    def test_missing_text_in_response_raises(self):
        response = _FakeResponse(200, {"unexpected": "shape"})
        calls, post = self._post_recorder(response)
        with _env(ASR_PROVIDER="rewind", REWIND_API_KEY="rw_test_key"):
            with patch.object(cloud_stt.requests, "post", post):
                with self.assertRaises(RuntimeError) as raised:
                    cloud_stt.transcribe_audio_bytes(b"x", filename="a.wav")
        self.assertIn("Could not find transcript", str(raised.exception))

    def test_nested_result_text_is_found(self):
        response = _FakeResponse(200, {"result": {"text": "nested words"}})
        calls, post = self._post_recorder(response)
        with _env(ASR_PROVIDER="rewind", REWIND_API_KEY="rw_test_key"):
            with patch.object(cloud_stt.requests, "post", post):
                result = cloud_stt.transcribe_audio_bytes(b"x", filename="a.wav")
        self.assertEqual(result, "nested words")

    def test_literal_transcription_key_is_found(self):
        response = _FakeResponse(200, {"transcription": "plain words"})
        calls, post = self._post_recorder(response)
        with _env(ASR_PROVIDER="elevenlabs", ELEVENLABS_API_KEY="el_test_key"):
            with patch.object(cloud_stt.requests, "post", post):
                result = cloud_stt.transcribe_audio_bytes(b"x", filename="a.wav")
        self.assertEqual(result, "plain words")

    def test_local_provider_refuses_cloud_transcribe(self):
        with _env():
            with self.assertRaises(RuntimeError):
                cloud_stt.transcribe_audio_bytes(b"x", filename="a.wav")
        for provider in ("lite", "pro", "ultra", "local"):
            with self.subTest(provider=provider):
                with _env(ASR_PROVIDER=provider):
                    with self.assertRaises(RuntimeError):
                        cloud_stt.transcribe_audio_bytes(b"x", filename="a.wav")


class CloudAsrFactoryTests(unittest.TestCase):
    def test_get_asr_local_returns_sherpa(self):
        with _env():
            self.assertIsInstance(adapter._get_asr(), adapter._SherpaOnnxASR)

    def test_get_asr_local_presets_return_sherpa(self):
        for provider in ("local", "lite", "pro", "ultra"):
            with self.subTest(provider=provider):
                with _env(ASR_PROVIDER=provider):
                    self.assertIsInstance(
                        adapter._get_asr(), adapter._SherpaOnnxASR
                    )

    def test_get_asr_cloud_returns_cloud_asr(self):
        with _env(ASR_PROVIDER="openai"):
            asr = adapter._get_asr()
        self.assertIsInstance(asr, adapter._CloudASR)
        self.assertEqual(asr.provider, "openai")

    def test_get_asr_unknown_provider_raises(self):
        with _env(ASR_PROVIDER="bogus"):
            with self.assertRaises(RuntimeError):
                adapter._get_asr()

    def test_asr_available_cloud_provider_needs_no_sherpa(self):
        with _env(ASR_PROVIDER="openrouter"), patch.object(
            adapter, "_sherpa_available", return_value=False
        ):
            self.assertTrue(adapter._asr_available())

    def test_asr_available_local_depends_on_sherpa(self):
        with _env(ASR_PROVIDER="local"), patch.object(
            adapter, "_sherpa_available", return_value=False
        ):
            self.assertFalse(adapter._asr_available())
        with _env(ASR_PROVIDER="local"), patch.object(
            adapter, "_sherpa_available", return_value=True
        ):
            self.assertTrue(adapter._asr_available())
        for provider in ("lite", "pro", "ultra"):
            with self.subTest(provider=provider):
                with _env(ASR_PROVIDER=provider), patch.object(
                    adapter, "_sherpa_available", return_value=False
                ):
                    self.assertFalse(adapter._asr_available())

    def test_asr_available_unknown_provider_claims_available(self):
        # A bogus provider must surface through the loud transcription
        # path, not be silently gated off.
        with _env(ASR_PROVIDER="bogus"):
            self.assertTrue(adapter._asr_available())


class CloudAsrTranscribeTests(unittest.TestCase):
    def test_audio_contract_matches_local_backend(self):
        with _env(ASR_PROVIDER="openai", OPENAI_API_KEY="oai_test_key"):
            uploader = Mock(return_value="cloud text")
            with patch.object(
                cloud_stt, "transcribe_audio_bytes", uploader
            ):
                asr = adapter._CloudASR("openai")
                result = asr.transcribe(
                    io.BytesIO(b" audio-bytes "),
                    mimetype="audio/wav",
                    extension=".wav",
                    language="en",
                )
        self.assertEqual(result, "### Audio Transcript:\ncloud text")
        args, kwargs = uploader.call_args
        self.assertEqual(args[0], b" audio-bytes ")
        self.assertEqual(kwargs["filename"], "audio.wav")
        self.assertEqual(kwargs["language"], "en")

    def test_extension_drives_upload_filename(self):
        with _env(ASR_PROVIDER="rewind", REWIND_API_KEY="rw_test_key"):
            uploader = Mock(return_value="text")
            with patch.object(
                cloud_stt, "transcribe_audio_bytes", uploader
            ):
                asr = adapter._CloudASR("rewind")
                asr.transcribe(
                    io.BytesIO(b"mp3-bytes"),
                    mimetype="audio/mpeg",
                    extension=".mp3",
                )
        _, kwargs = uploader.call_args
        self.assertEqual(kwargs["filename"], "audio.mp3")

    def test_video_is_reduced_to_audio_first(self):
        with tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False
        ) as handle:
            handle.write(b"extracted-audio")
            wav_path = handle.name
        fake_sherpa = Mock()
        fake_sherpa._extract_audio_from_video = Mock(return_value=wav_path)
        with _env(ASR_PROVIDER="openai", OPENAI_API_KEY="oai_test_key"):
            uploader = Mock(return_value="video text")
            with patch.object(
                adapter, "_SherpaOnnxASR", return_value=fake_sherpa
            ), patch.object(
                cloud_stt, "transcribe_audio_bytes", uploader
            ):
                asr = adapter._CloudASR("openai")
                result = asr.transcribe(
                    io.BytesIO(b"video-bytes"),
                    mimetype="video/mp4",
                    extension=".mp4",
                )
        self.assertEqual(result, "### Video Transcript:\nvideo text")
        fake_sherpa._extract_audio_from_video.assert_called_once()
        args, kwargs = uploader.call_args
        self.assertEqual(args[0], b"extracted-audio")
        self.assertEqual(kwargs["filename"], "audio.wav")

    def test_diarize_warns_and_continues_without_labels(self):
        stderr = io.StringIO()
        with _env(
            ASR_PROVIDER="openai",
            OPENAI_API_KEY="oai_test_key",
            SHERPA_ASR_DIARIZE="1",
        ):
            uploader = Mock(return_value="words")
            with patch.object(
                cloud_stt, "transcribe_audio_bytes", uploader
            ), redirect_stderr(stderr):
                asr = adapter._CloudASR("openai")
                result = asr.transcribe(
                    io.BytesIO(b"audio"), mimetype="audio/wav", extension=".wav"
                )
        self.assertEqual(result, "### Audio Transcript:\nwords")
        self.assertIn(
            "does not support speaker diarization", stderr.getvalue()
        )


if __name__ == "__main__":
    unittest.main()
