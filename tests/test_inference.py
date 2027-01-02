"""Unit tests for the unified inference provider selection.

No network, no model downloads: the HTTP layer (``common.inference._urlopen``)
and the local backend (``common.inference.get_teapot_llm``) are stubbed.
"""

import io
import json
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import inference  # noqa: E402
from common.inference import (  # noqa: E402
    OpenAIInference,
    get_inference_provider,
    inference_backend_is_openai,
)

class _FakeResp:
    def __init__(self, status, payload):
        self.status = status
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _http_error(url, code, payload):
    body = json.dumps(payload).encode("utf-8")
    return urllib.error.HTTPError(url, code, "error", None, io.BytesIO(body))


class _StubHTTP:
    """Callable stand-in for ``common.inference._urlopen``.

    ``handler(req)`` must return a ``_FakeResp`` or raise an exception.
    """

    def __init__(self):
        self.calls = []
        self.handler = None

    def __call__(self, req, timeout=None):
        self.calls.append((req, timeout))
        assert self.handler is not None, "no handler configured for the HTTP stub"
        return self.handler(req)


class InferenceTestCase(unittest.TestCase):
    def setUp(self):
        inference._provider = None
        inference._shared_openai = None
        self.addCleanup(setattr, inference, "_provider", None)
        self.addCleanup(setattr, inference, "_shared_openai", None)
        self.http = _StubHTTP()
        self.http_patch = mock.patch.object(inference, "_urlopen", self.http)
        self.http_patch.start()
        self.addCleanup(self.http_patch.stop)
        self.local = object()
        self.local_patch = mock.patch.object(
            inference, "get_teapot_llm", return_value=self.local
        )
        self.local_patch.start()
        self.addCleanup(self.local_patch.stop)

    def env(self, **overrides):
        base = {
            "INFERENCE_PROVIDER": "auto",
            "OPENAI_API_KEY": "",
            "OPENAI_BASE_URL": "",
            "INFERENCE_MODEL": "",
        }
        base.update(overrides)
        return mock.patch.dict(os.environ, base)


class SelectionTests(InferenceTestCase):
    def test_auto_without_key_uses_local(self):
        with self.env():
            self.assertIs(get_inference_provider(), self.local)
        self.assertEqual(self.http.calls, [])

    def test_auto_with_usable_openai_key_uses_openai(self):
        def handler(req):
            self.assertEqual(req.get_method(), "POST")
            self.assertTrue(req.full_url.endswith("/chat/completions"))
            self.assertEqual(
                req.get_header("Authorization"), "Bearer sk-test-key"
            )
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["model"], "gpt-6-luna")
            self.assertEqual(body["max_completion_tokens"], 1)
            return _FakeResp(200, {"choices": [{"message": {"content": "pong"}}]})

        self.http.handler = handler
        with self.env(OPENAI_API_KEY="sk-test-key"):
            provider = get_inference_provider()
        self.assertIsInstance(provider, OpenAIInference)
        self.assertEqual(provider.model, "gpt-6-luna")

    def test_auto_with_unusable_openai_key_falls_back_to_local(self):
        def handler(req):
            raise _http_error(
                req.full_url,
                404,
                {"error": {"message": "That model does not exist"}},
            )

        self.http.handler = handler
        with self.env(OPENAI_API_KEY="sk-test-key"):
            provider = get_inference_provider()
        self.assertIs(provider, self.local)

    def test_auto_with_probe_network_error_falls_back_to_local(self):
        def handler(req):
            raise urllib.error.URLError("no route to host")

        self.http.handler = handler
        with self.env(OPENAI_API_KEY="sk-test-key"):
            provider = get_inference_provider()
        self.assertIs(provider, self.local)

    def test_local_preference_never_calls_openai(self):
        with self.env(INFERENCE_PROVIDER="local", OPENAI_API_KEY="sk-test-key"):
            self.assertIs(get_inference_provider(), self.local)
        self.assertEqual(self.http.calls, [])

    def test_openai_preference_forces_openai_despite_probe_failure(self):
        def handler(req):
            raise _http_error(
                req.full_url,
                403,
                {"error": {"message": "Project does not have access to model"}},
            )

        self.http.handler = handler
        with self.env(INFERENCE_PROVIDER="openai", OPENAI_API_KEY="sk-test-key"):
            provider = get_inference_provider()
        self.assertIsInstance(provider, OpenAIInference)

    def test_openai_preference_without_key_falls_back_to_local(self):
        with self.env(INFERENCE_PROVIDER="openai"):
            self.assertIs(get_inference_provider(), self.local)
        self.assertEqual(self.http.calls, [])

    def test_unknown_preference_is_treated_as_auto(self):
        with self.env(INFERENCE_PROVIDER="bogus"):
            self.assertIs(get_inference_provider(), self.local)

    def test_model_override_via_env(self):
        def handler(req):
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["model"], "my-custom-model")
            return _FakeResp(200, {"choices": [{"message": {"content": "pong"}}]})

        self.http.handler = handler
        with self.env(OPENAI_API_KEY="sk-test-key", INFERENCE_MODEL="my-custom-model"):
            provider = get_inference_provider()
        self.assertEqual(provider.model, "my-custom-model")

    def test_base_url_override_via_env(self):
        def handler(req):
            self.assertTrue(req.full_url.startswith("http://localhost:8080/v1/chat/completions"))
            return _FakeResp(200, {"choices": [{"message": {"content": "pong"}}]})

        self.http.handler = handler
        with self.env(OPENAI_API_KEY="sk-test-key", OPENAI_BASE_URL="http://localhost:8080/v1/"):
            provider = get_inference_provider()
        self.assertEqual(provider.base_url, "http://localhost:8080/v1")

    def test_provider_selection_is_cached(self):
        def handler(req):
            return _FakeResp(200, {"choices": [{"message": {"content": "pong"}}]})

        self.http.handler = handler
        with self.env(OPENAI_API_KEY="sk-test-key"):
            first = get_inference_provider()
            second = get_inference_provider()
        self.assertIs(first, second)
        self.assertEqual(len(self.http.calls), 1)

    def test_no_backend_available_returns_none(self):
        self.local_patch.stop()
        with mock.patch.object(inference, "get_teapot_llm", return_value=None):
            with self.env():
                self.assertIsNone(get_inference_provider())


class ConsolidatedModelTests(InferenceTestCase):
    """``INFERENCE_MODEL``: consolidated model, interpreted per backend."""

    def test_consolidated_env_used_for_probe_model(self):
        def handler(req):
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["model"], "consolidated-model")
            return _FakeResp(200, {"choices": [{"message": {"content": "pong"}}]})

        self.http.handler = handler
        with self.env(OPENAI_API_KEY="sk-test-key", INFERENCE_MODEL="consolidated-model"):
            provider = get_inference_provider()
        self.assertEqual(provider.model, "consolidated-model")

    def test_legacy_openai_inference_model_env_is_ignored(self):
        def handler(req):
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["model"], "consolidated-model")
            return _FakeResp(200, {"choices": [{"message": {"content": "pong"}}]})

        self.http.handler = handler
        with self.env(
            OPENAI_API_KEY="sk-test-key",
            INFERENCE_MODEL="consolidated-model",
            OPENAI_INFERENCE_MODEL="openai-specific",
        ):
            provider = get_inference_provider()
        self.assertEqual(provider.model, "consolidated-model")

    def test_consolidated_falls_back_to_default(self):
        self.http.handler = (
            lambda req: _FakeResp(
                200, {"choices": [{"message": {"content": "pong"}}]}
            )
        )
        with self.env(OPENAI_API_KEY="sk-test-key"):
            provider = get_inference_provider()
        self.assertEqual(provider.model, inference.DEFAULT_OPENAI_MODEL)


class GenerateTests(InferenceTestCase):
    def test_generate_posts_chat_completion_and_returns_content(self):
        provider = OpenAIInference(api_key="sk-test-key", model="gpt-6-luna", base_url="https://api.openai.com/v1")

        def handler(req):
            if req.get_method() == "POST":
                body = json.loads(req.data.decode("utf-8"))
                assert body["model"] == "gpt-6-luna"
                assert body["messages"] == [{"role": "user", "content": "hola"}]
                assert body["max_completion_tokens"] == 32
                assert "temperature" not in body
                assert req.get_header("Content-type") == "application/json"
                return _FakeResp(
                    200,
                    {"choices": [{"message": {"content": "  respuesta  "}}]},
                )
            return _FakeResp(200, {"id": "gpt-6-luna"})

        self.http.handler = handler
        self.assertEqual(provider.generate("hola", max_tokens=32), "respuesta")

    def test_user_agent_header_is_sent(self):
        provider = OpenAIInference(api_key="sk-test-key", model="m", base_url="https://api.openai.com/v1")

        def handler(req):
            self.assertEqual(req.get_header("User-agent"), inference.DEFAULT_OPENAI_USER_AGENT)
            return _FakeResp(200, {"choices": [{"message": {"content": "ok"}}]})

        self.http.handler = handler
        with mock.patch.dict(os.environ, {"OPENAI_USER_AGENT": ""}):
            provider.generate("hi", max_tokens=4)

    def test_user_agent_override_via_env(self):
        provider = OpenAIInference(api_key="sk-test-key", model="m", base_url="https://api.openai.com/v1")

        def handler(req):
            self.assertEqual(req.get_header("User-agent"), "custom-gateway-ua/1.0")
            return _FakeResp(200, {"choices": [{"message": {"content": "ok"}}]})

        self.http.handler = handler
        with mock.patch.dict(os.environ, {"OPENAI_USER_AGENT": "custom-gateway-ua/1.0"}):
            provider.generate("hi", max_tokens=4)

    def test_generate_retries_with_legacy_max_tokens_on_400(self):
        provider = OpenAIInference(api_key="sk-test-key", model="legacy-model", base_url="https://api.openai.com/v1")
        seen = []

        def handler(req):
            body = json.loads(req.data.decode("utf-8"))
            seen.append(body)
            if "max_completion_tokens" in body:
                raise _http_error(
                    req.full_url,
                    400,
                    {"error": {"message": "Unsupported parameter: 'max_completion_tokens' is not supported with this model."}},
                )
            return _FakeResp(200, {"choices": [{"message": {"content": "ok"}}]})

        self.http.handler = handler
        self.assertEqual(provider.generate("hi", max_tokens=8), "ok")
        self.assertEqual(len(seen), 2)
        self.assertNotIn("max_completion_tokens", seen[1])
        self.assertEqual(seen[1]["max_tokens"], 8)

    def test_generate_raises_runtime_error_with_api_message(self):
        provider = OpenAIInference(api_key="sk-test-key", model="gpt-6-luna", base_url="https://api.openai.com/v1")

        def handler(req):
            raise _http_error(
                req.full_url,
                403,
                {"error": {"message": "Project does not have access to model `gpt-6-luna`", "code": "model_not_found"}},
            )

        self.http.handler = handler
        with self.assertRaises(RuntimeError) as ctx:
            provider.generate("hi", max_tokens=8)
        self.assertIn("403", str(ctx.exception))
        self.assertIn("does not have access", str(ctx.exception))

    def test_generate_empty_choices_returns_empty_string(self):
        provider = OpenAIInference(api_key="sk-test-key", model="gpt-6-luna", base_url="https://api.openai.com/v1")
        self.http.handler = lambda req: _FakeResp(200, {"choices": []})
        self.assertEqual(provider.generate("hi", max_tokens=8), "")

    def test_generate_explicit_sampling_params_are_sent(self):
        provider = OpenAIInference(api_key="sk-test-key", model="gpt-6-luna", base_url="https://api.openai.com/v1")

        def handler(req):
            body = json.loads(req.data.decode("utf-8"))
            assert body["temperature"] == 0.3
            assert body["top_p"] == 0.7
            return _FakeResp(200, {"choices": [{"message": {"content": "ok"}}]})

        self.http.handler = handler
        provider.generate("hi", max_tokens=8, temperature=0.3, top_p=0.7, thinking=True)

    def test_is_usable_caches_probe_result(self):
        provider = OpenAIInference(api_key="sk-test-key", model="gpt-6-luna", base_url="https://api.openai.com/v1")
        self.http.handler = lambda req: _FakeResp(200, {"choices": [{"message": {"content": "pong"}}]})
        self.assertTrue(provider.is_usable())
        self.assertTrue(provider.is_usable())
        self.assertEqual(len(self.http.calls), 1)

    def test_is_usable_records_probe_error(self):
        provider = OpenAIInference(api_key="sk-test-key", model="gpt-6-luna", base_url="https://api.openai.com/v1")

        def handler(req):
            raise _http_error(req.full_url, 404, {"error": {"message": "That model does not exist"}})

        self.http.handler = handler
        self.assertFalse(provider.is_usable())
        self.assertIn("404", provider.last_probe_error)
        self.assertIn("does not exist", provider.last_probe_error)


class BackendIsOpenAITests(InferenceTestCase):
    def test_local_preference_never_probes(self):
        with self.env(INFERENCE_PROVIDER="local", OPENAI_API_KEY="sk-test-key"):
            self.assertFalse(inference_backend_is_openai())
        self.assertEqual(self.http.calls, [])

    def test_openai_preference_is_true_without_probe(self):
        with self.env(INFERENCE_PROVIDER="openai", OPENAI_API_KEY="sk-test-key"):
            self.assertTrue(inference_backend_is_openai())
        self.assertEqual(self.http.calls, [])

    def test_openai_preference_is_true_without_key(self):
        # Forced OpenAI: the embeddings path follows the provider choice
        # even when the key is missing; calls then fail loudly.
        with self.env(INFERENCE_PROVIDER="openai", OPENAI_API_KEY=""):
            self.assertTrue(inference_backend_is_openai())

    def test_auto_without_key_is_false_without_probe(self):
        with self.env(INFERENCE_PROVIDER="auto", OPENAI_API_KEY=""):
            self.assertFalse(inference_backend_is_openai())
        self.assertEqual(self.http.calls, [])

    def test_auto_with_usable_key_is_true(self):
        def handler(req):
            return _FakeResp(200, {"choices": [{"message": {"content": "pong"}}]})

        self.http.handler = handler
        with self.env(INFERENCE_PROVIDER="auto", OPENAI_API_KEY="sk-test-key"):
            self.assertTrue(inference_backend_is_openai())

    def test_auto_with_unusable_key_is_false(self):
        def handler(req):
            raise _http_error(
                req.full_url, 403, {"error": {"message": "Upgrade your plan"}}
            )

        self.http.handler = handler
        with self.env(INFERENCE_PROVIDER="auto", OPENAI_API_KEY="sk-test-key"):
            self.assertFalse(inference_backend_is_openai())

    def test_probe_is_shared_with_inference_selector(self):
        def handler(req):
            return _FakeResp(200, {"choices": [{"message": {"content": "pong"}}]})

        self.http.handler = handler
        with self.env(INFERENCE_PROVIDER="auto", OPENAI_API_KEY="sk-test-key"):
            self.assertIsNotNone(get_inference_provider())
            self.assertTrue(inference_backend_is_openai())
        # One probe total across both consumers.
        self.assertEqual(len(self.http.calls), 1)


class ResolveBaseUrlTests(unittest.TestCase):
    def test_default_when_unset(self):
        with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": ""}):
            self.assertEqual(inference.resolve_openai_base_url(), "https://api.openai.com/v1")

    def test_override_and_trailing_slash_normalized(self):
        for base in ("http://gateway.test/v1", "http://gateway.test/v1/", "  http://gateway.test/v1/  "):
            with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": base}):
                self.assertEqual(inference.resolve_openai_base_url(), "http://gateway.test/v1")

    def test_constructor_uses_shared_resolution_when_no_explicit_url(self):
        with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": "http://gateway.test/v1/"}):
            provider = OpenAIInference(api_key="sk-x", model="m")
        self.assertEqual(provider.base_url, "http://gateway.test/v1")

    def test_explicit_url_wins_over_shared_env(self):
        with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": "http://gateway.test/v1"}):
            provider = OpenAIInference(api_key="sk-x", model="m", base_url="http://other.test/v1/")
        self.assertEqual(provider.base_url, "http://other.test/v1")


if __name__ == "__main__":
    unittest.main()
