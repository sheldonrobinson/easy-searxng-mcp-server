"""Regression tests for local and remote VectorRAG embeddings."""

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import main  # noqa: E402
import llm_search.adapter as adapter  # noqa: E402
from searxng_mcp.adapters import SearchResult, SearchResultCollection  # noqa: E402
from searxng_mcp.client import SearchParameters, SearchQuery  # noqa: E402
from shared.types import TavilyResponse, TavilyResult  # noqa: E402


class FakeEmbeddingResponse:
    status = 200

    def __init__(self, embeddings):
        self._embeddings = embeddings

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def json(self):
        return {
            "data": [
                {"index": index, "embedding": embedding}
                for index, embedding in enumerate(self._embeddings)
            ]
        }

    async def text(self):
        return "embedding error"


class FakeEmbeddingSession:
    def __init__(self, embeddings):
        self.response = FakeEmbeddingResponse(embeddings)
        self.requests = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    def post(self, url, **kwargs):
        self.requests.append((url, kwargs))
        return self.response


class FakeTokenizer:
    def __init__(self, input_ids):
        self.input_ids = input_ids
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return {
            "input_ids": self.input_ids,
            "token_type_ids": [
                [0] * len(sequence) for sequence in self.input_ids
            ],
        }


class VectorRAGRemoteTests(IsolatedAsyncioTestCase):
    async def test_openai_alias_key_and_default_dimension(self):
        session = FakeEmbeddingSession([[0.25] * 384])
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-secret", "OPENAI_BASE_URL": "", "JINA_API_KEY": ""}),
            patch.object(
                adapter.aiohttp, "ClientSession", return_value=session
            ),
        ):
            rag = adapter._VectorRAG(
                embeddings_url="openai",
                model="text-embedding-3-small",
            )
            vectors = await rag._embed(["hello"])

        self.assertEqual(vectors, [[0.25] * 384])
        self.assertEqual(len(session.requests), 1)
        url, kwargs = session.requests[0]
        self.assertEqual(url, "https://api.openai.com/v1/embeddings")
        self.assertEqual(
            kwargs["headers"]["Authorization"], "Bearer test-secret"
        )
        self.assertEqual(kwargs["json"]["model"], "text-embedding-3-small")
        self.assertEqual(kwargs["json"]["dimensions"], 384)

    async def test_openai_alias_uses_shared_base_url(self):
        session = FakeEmbeddingSession([[0.25] * 384])
        for base in ("http://gateway.test/v1", "http://gateway.test/v1/"):
            with (
                patch.dict(
                    os.environ,
                    {"OPENAI_API_KEY": "test-secret", "OPENAI_BASE_URL": base, "JINA_API_KEY": ""},
                ),
                patch.object(
                    adapter.aiohttp, "ClientSession", return_value=session
                ),
            ):
                rag = adapter._VectorRAG(
                    embeddings_url="openai",
                    model="text-embedding-3-small",
                )
                await rag._embed(["hello"])

            url, kwargs = session.requests[-1]
            self.assertEqual(url, "http://gateway.test/v1/embeddings")
            self.assertEqual(
                kwargs["headers"]["Authorization"], "Bearer test-secret"
            )

    async def test_openai_alias_and_inference_share_base_url_resolution(self):
        # The embeddings alias and the inference provider resolve
        # OPENAI_BASE_URL through the same helper.
        from common.inference import resolve_openai_base_url

        for base, expected in (
            ("", "https://api.openai.com/v1"),
            ("http://gateway.test/v1", "http://gateway.test/v1"),
            ("http://gateway.test/v1/", "http://gateway.test/v1"),
        ):
            with patch.dict(os.environ, {"OPENAI_BASE_URL": base}):
                self.assertEqual(resolve_openai_base_url(), expected)

    async def test_jina_key_preferred_over_openai_key(self):
        session = FakeEmbeddingSession([[0.25] * 768])
        with (
            patch.dict(
                os.environ,
                {"JINA_API_KEY": "jina_test", "OPENAI_API_KEY": "openai_test"},
            ),
            patch.object(
                adapter.aiohttp, "ClientSession", return_value=session
            ),
        ):
            rag = adapter._VectorRAG(
                embeddings_url="https://api.jina.ai/v1/embeddings",
                model="jina-embeddings-v5.1-omni-nano",
                dim=768,
            )
            vectors = await rag._embed(["hello"])

        self.assertEqual(vectors, [[0.25] * 768])
        url, kwargs = session.requests[0]
        self.assertEqual(url, "https://api.jina.ai/v1/embeddings")
        self.assertEqual(
            kwargs["headers"]["Authorization"], "Bearer jina_test"
        )
        self.assertEqual(
            kwargs["json"]["model"], "jina-embeddings-v5.1-omni-nano"
        )
        self.assertEqual(kwargs["json"]["dimensions"], 768)

    async def test_jina_key_used_when_only_jina_key_set(self):
        session = FakeEmbeddingSession([[0.5]])
        environment = dict(os.environ)
        environment.pop("OPENAI_API_KEY", None)
        environment["JINA_API_KEY"] = "jina_only"
        with (
            patch.dict(os.environ, environment, clear=True),
            patch.object(
                adapter.aiohttp, "ClientSession", return_value=session
            ),
        ):
            rag = adapter._VectorRAG(
                embeddings_url="https://api.jina.ai/v1/embeddings",
                model="jina-embeddings-v5.1-omni-nano",
                dim=1,
            )
            await rag._embed(["hello"])

        _url, kwargs = session.requests[0]
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer jina_only")

    async def test_openai_alias_prefers_jina_key_when_set(self):
        # Explicit ``EMBEDDINGS_URL=openai`` resolves to the
        # OpenAI-compatible endpoint; per the embeddings key matrix a
        # separately set JINA_API_KEY is used as the token for embeddings
        # (we are using a separate token for embeddings).
        session = FakeEmbeddingSession([[0.25] * 384])
        with (
            patch.dict(
                os.environ,
                {
                    "EMBEDDINGS_URL": "openai",
                    "OPENAI_API_KEY": "oai_secret",
                    "JINA_API_KEY": "jina_secret",
                    "OPENAI_BASE_URL": "",
                },
                clear=True,
            ),
            patch.object(
                adapter.aiohttp, "ClientSession", return_value=session
            ),
        ):
            settings = adapter._get_embedding_settings(
                adapter.SearXAdapterConfig()
            )
            rag = adapter._VectorRAG(
                embeddings_url=settings["embeddings_url"],
                model="text-embedding-3-small",
            )
            await rag._embed(["hello"])

        self.assertEqual(rag._api_key, "jina_secret")
        url, kwargs = session.requests[0]
        self.assertEqual(url, "https://api.openai.com/v1/embeddings")
        self.assertEqual(
            kwargs["headers"]["Authorization"], "Bearer jina_secret"
        )

    async def test_openai_alias_falls_back_to_openai_key_when_jina_unset(self):
        # Same endpoint with no separately set JINA_API_KEY: OPENAI_API_KEY
        # authenticates (and no Authorization header leaks elsewhere).
        session = FakeEmbeddingSession([[0.25] * 384])
        with (
            patch.dict(
                os.environ,
                {
                    "EMBEDDINGS_URL": "openai",
                    "OPENAI_API_KEY": "oai_secret",
                    "JINA_API_KEY": "",
                    "OPENAI_BASE_URL": "",
                },
                clear=True,
            ),
            patch.object(
                adapter.aiohttp, "ClientSession", return_value=session
            ),
        ):
            settings = adapter._get_embedding_settings(
                adapter.SearXAdapterConfig()
            )
            rag = adapter._VectorRAG(
                embeddings_url=settings["embeddings_url"],
                model="text-embedding-3-small",
            )
            await rag._embed(["hello"])

        self.assertEqual(rag._api_key, "oai_secret")
        url, kwargs = session.requests[0]
        self.assertEqual(url, "https://api.openai.com/v1/embeddings")
        self.assertEqual(
            kwargs["headers"]["Authorization"], "Bearer oai_secret"
        )

    async def test_openai_alias_arg_prefers_jina_key_when_set(self):
        # Same key matrix when the alias arrives via the constructor
        # argument (e.g. CLI --embeddings-url openai).
        session = FakeEmbeddingSession([[0.25] * 384])
        with (
            patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "oai_secret",
                    "JINA_API_KEY": "jina_secret",
                    "OPENAI_BASE_URL": "",
                },
                clear=True,
            ),
            patch.object(
                adapter.aiohttp, "ClientSession", return_value=session
            ),
        ):
            rag = adapter._VectorRAG(
                embeddings_url="openai",
                model="text-embedding-3-small",
            )
            await rag._embed(["hello"])

        self.assertEqual(rag._api_key, "jina_secret")
        url, kwargs = session.requests[0]
        self.assertEqual(
            kwargs["headers"]["Authorization"], "Bearer jina_secret"
        )

    def test_default_endpoint_prefers_jina_key_when_set(self):
        # Default (no EMBEDDINGS_URL anywhere) + forced OpenAI provider:
        # a separately set JINA_API_KEY is the embeddings token.
        with (
            patch.dict(
                os.environ,
                {
                    "INFERENCE_PROVIDER": "openai",
                    "OPENAI_API_KEY": "oai_secret",
                    "JINA_API_KEY": "jina_secret",
                    "OPENAI_BASE_URL": "",
                    "EMBEDDINGS_URL": "",
                },
                clear=True,
            ),
        ):
            rag = adapter._VectorRAG()

        self.assertEqual(rag._api_key, "jina_secret")

    def test_default_endpoint_falls_back_to_openai_key_when_jina_unset(self):
        with (
            patch.dict(
                os.environ,
                {
                    "INFERENCE_PROVIDER": "openai",
                    "OPENAI_API_KEY": "oai_secret",
                    "JINA_API_KEY": "",
                    "OPENAI_BASE_URL": "",
                    "EMBEDDINGS_URL": "",
                },
                clear=True,
            ),
        ):
            rag = adapter._VectorRAG()

        self.assertEqual(rag._api_key, "oai_secret")

    def test_embeddings_url_resolves_full_jina_url(self):
        # A full URL is used as-is; model/dim come from the environment.
        with patch.dict(
            os.environ,
            {
                "EMBEDDINGS_URL": "https://api.jina.ai/v1/embeddings",
                "EMBEDDINGS_MODEL": "jina-embeddings-v5.1-omni-nano",
                "EMBEDDINGS_DIM": "768",
            },
            clear=True,
        ):
            settings = adapter._get_embedding_settings(
                adapter.SearXAdapterConfig()
            )
        self.assertEqual(
            settings["embeddings_url"], "https://api.jina.ai/v1/embeddings"
        )
        self.assertEqual(
            settings["embeddings_model"], "jina-embeddings-v5.1-omni-nano"
        )
        self.assertEqual(settings["embeddings_dim"], 768)

    def test_cli_embeddings_url_beats_env_url(self):
        with patch.dict(
            os.environ,
            {"EMBEDDINGS_URL": "https://api.jina.ai/v1/embeddings"},
            clear=True,
        ):
            settings = adapter._get_embedding_settings(
                adapter.SearXAdapterConfig(
                    embeddings_url="https://cli.test/embeddings"
                )
            )
        self.assertEqual(settings["embeddings_url"], "https://cli.test/embeddings")

    def test_openai_alias_env_resolves(self):
        with patch.dict(
            os.environ,
            {"EMBEDDINGS_URL": "openai"},
            clear=True,
        ):
            settings = adapter._get_embedding_settings(
                adapter.SearXAdapterConfig()
            )
        self.assertEqual(settings["embeddings_url"], "openai")

    async def test_full_endpoint_is_not_suffixed_when_jina_key_set(self):
        session = FakeEmbeddingSession([[0.5]])
        environment = dict(os.environ)
        environment["JINA_API_KEY"] = "jina_test"
        with (
            patch.dict(os.environ, environment, clear=True),
            patch.object(
                adapter.aiohttp, "ClientSession", return_value=session
            ),
        ):
            rag = adapter._VectorRAG(
                embeddings_url="https://example.test/v1/embeddings/",
                model="remote-model",
                dim=1,
            )
            await rag._embed(["hello"])

        url, kwargs = session.requests[0]
        self.assertEqual(url, "https://example.test/v1/embeddings")
        self.assertEqual(
            kwargs["headers"]["Authorization"], "Bearer jina_test"
        )

    def test_custom_endpoint_requires_jina_key(self):
        # An explicitly configured full-URL endpoint must never receive
        # OPENAI_API_KEY; without JINA_API_KEY it is a configuration error.
        environment = dict(os.environ)
        environment.pop("JINA_API_KEY", None)
        environment["OPENAI_API_KEY"] = "oai_test_key"
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaises(RuntimeError) as raised:
                adapter._VectorRAG(
                    embeddings_url="https://example.test/v1/embeddings/",
                    model="remote-model",
                    dim=1,
                )
        self.assertIn("JINA_API_KEY", str(raised.exception))


class _FakeUrllibResp:
    def __init__(self, payload):
        self.status = 200
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class EmbeddingsOpenAIDefaultTests(unittest.TestCase):
    """Defaults when EMBEDDINGS_URL is not configured."""

    @staticmethod
    def _reset_probe():
        import common.inference as ci

        return patch.object(ci, "_shared_openai", None)

    def test_provider_openai_defaults_to_openai_embeddings_endpoint(self):
        with (
            patch.dict(
                os.environ,
                {
                    "INFERENCE_PROVIDER": "openai",
                    "OPENAI_API_KEY": "oai_key",
                    "JINA_API_KEY": "jina_test",  # separate token for embeddings: used
                    "OPENAI_BASE_URL": "",
                    "EMBEDDINGS_URL": "",
                    "EMBEDDINGS_MODEL": "",
                },
                clear=True,
            ),
            self._reset_probe(),
        ):
            rag = adapter._VectorRAG()

        self.assertEqual(
            rag._embeddings_url, "https://api.openai.com/v1/embeddings"
        )
        self.assertEqual(rag._api_key, "jina_test")
        self.assertEqual(rag._model, "")

    def test_provider_openai_default_honors_openai_base_url(self):
        for base in ("http://gw.test/v1", "http://gw.test/v1/"):
            with (
                patch.dict(
                    os.environ,
                    {
                        "INFERENCE_PROVIDER": "openai",
                        "OPENAI_API_KEY": "oai_key",
                        "OPENAI_BASE_URL": base,
                        "EMBEDDINGS_URL": "",
                    },
                    clear=True,
                ),
                self._reset_probe(),
            ):
                rag = adapter._VectorRAG(dim=768)
            self.assertEqual(rag._embeddings_url, "http://gw.test/v1/embeddings")

    def test_provider_local_keeps_local_ct2_default(self):
        with patch.dict(
            os.environ,
            {
                "INFERENCE_PROVIDER": "local",
                "OPENAI_API_KEY": "oai_key",
                "EMBEDDINGS_URL": "",
            },
            clear=True,
        ):
            rag = adapter._VectorRAG()

        self.assertIsNone(rag._embeddings_url)
        self.assertEqual(rag._model, adapter.DEFAULT_LOCAL_EMBEDDINGS_MODEL)

    def test_provider_auto_with_usable_key_defaults_to_openai(self):
        def fake_urlopen(req, timeout=None):
            return _FakeUrllibResp(
                {"choices": [{"message": {"content": "pong"}}]}
            )

        with (
            patch.dict(
                os.environ,
                {
                    "INFERENCE_PROVIDER": "auto",
                    "OPENAI_API_KEY": "oai_key",
                    "OPENAI_BASE_URL": "",
                    "EMBEDDINGS_URL": "",
                },
                clear=True,
            ),
            self._reset_probe(),
            patch("common.inference._urlopen", new=fake_urlopen),
        ):
            rag = adapter._VectorRAG(dim=768)

        self.assertEqual(
            rag._embeddings_url, "https://api.openai.com/v1/embeddings"
        )
        self.assertEqual(rag._api_key, "oai_key")

    def test_provider_auto_with_unusable_key_keeps_local_ct2_default(self):
        def fake_urlopen(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url,
                403,
                "forbidden",
                None,
                io.BytesIO(b'{"error":{"message":"Upgrade your plan"}}'),
            )

        with (
            patch.dict(
                os.environ,
                {
                    "INFERENCE_PROVIDER": "auto",
                    "OPENAI_API_KEY": "oai_key",
                    "OPENAI_BASE_URL": "",
                    "EMBEDDINGS_URL": "",
                },
                clear=True,
            ),
            self._reset_probe(),
            patch("common.inference._urlopen", new=fake_urlopen),
        ):
            rag = adapter._VectorRAG()

        self.assertIsNone(rag._embeddings_url)
        self.assertEqual(rag._model, adapter.DEFAULT_LOCAL_EMBEDDINGS_MODEL)


class VectorRAGLocalTests(IsolatedAsyncioTestCase):
    async def test_context_cleanup_uses_owned_temporary_directory(self):
        fake_db = SimpleNamespace(close=Mock())
        fake_zvec = SimpleNamespace(
            create_and_open=Mock(return_value=fake_db),
            FieldSchema=Mock(),
            VectorSchema=Mock(),
            CollectionSchema=Mock(),
            Doc=Mock(),
            Query=Mock(),
            DataType=SimpleNamespace(
                STRING="string", FLOAT="float", VECTOR_FP32="vector_fp32"
            ),
        )

        with patch.dict(sys.modules, {"zvec": fake_zvec}):
            async with adapter._VectorRAG() as rag:
                self.assertIs(rag._db, fake_db)
                self.assertIs(rag._zvec, fake_zvec)
                tmpdir = rag._tmpdir
                # zvec create_and_open requires a path that does not yet
                # exist; it creates the directory itself (the mock does not,
                # so the path is absent until real zvec runs).
                self.assertIn("easy-searxng-rag_", os.path.basename(tmpdir))
                self.assertFalse(os.path.exists(tmpdir))
                fake_zvec.create_and_open.assert_called_once_with(
                    tmpdir, fake_zvec.CollectionSchema.return_value
                )

        # The owned directory is removed and state is reset on exit.
        self.assertFalse(os.path.exists(tmpdir))
        self.assertIsNone(rag._db)
        self.assertIsNone(rag._tmpdir)
        self.assertIsNone(rag._zvec)
        fake_db.close.assert_called_once()

    @staticmethod
    def _real_zvec_available() -> bool:
        try:
            import zvec  # noqa: F401

            return True
        except ImportError:
            return False

    async def test_rerank_end_to_end_against_real_zvec(self):
        """Integration test against the real zvec library (skipped when
        zvec is not installed). Guards the create_and_open path
        requirements, Doc/Query construction, and score conversion."""
        if not self._real_zvec_available():
            self.skipTest("zvec is not installed")

        rag = adapter._VectorRAG(dim=2)
        async with rag:
            tmpdir = rag._tmpdir
            self.assertTrue(os.path.exists(tmpdir))  # zvec created it

            async def fake_embed(texts):
                return [
                    [1.0, 0.0] if "first" in t else [0.0, 1.0]
                    for t in texts
                ]

            rag._embed = fake_embed
            await rag.add_results(
                [
                    {
                        "url": "https://example.test/1",
                        "title": "One",
                        "content": "first doc",
                        "score": 1.0,
                    },
                    {
                        "url": "https://example.test/2",
                        "title": "Two",
                        "content": "second doc",
                        "score": 0.5,
                    },
                ]
            )
            ranked = await rag.rerank("first", top_k=2)

        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["url"], "https://example.test/1")
        self.assertEqual(ranked[1]["url"], "https://example.test/2")
        # Exact vector match -> similarity 1.0 -> distance 0.0; the
        # orthogonal document scores 0.0 -> distance 1.0.
        self.assertAlmostEqual(ranked[0]["_distance"], 0.0, places=5)
        self.assertAlmostEqual(ranked[1]["_distance"], 1.0, places=5)
        self.assertFalse(os.path.exists(tmpdir))
        self.assertIsNone(rag._db)

    @staticmethod
    def local_modules(model_path, encoder, tokenizer):
        snapshot_download = Mock(return_value=model_path)
        from_pretrained = Mock(return_value=tokenizer)
        modules = {
            "ctranslate2": SimpleNamespace(
                Encoder=Mock(return_value=encoder)
            ),
            "huggingface_hub": SimpleNamespace(
                snapshot_download=snapshot_download
            ),
            "transformers": SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=from_pretrained)
            ),
        }
        return modules, snapshot_download, from_pretrained

    async def test_embed_dispatches_to_local_backend_without_http(self):
        rag = adapter._VectorRAG(
            embeddings_url=None,
            model="keisuke-miyako/all-MiniLM-L6-v2-ct2-int8",
            dim=384,
        )
        with (
            patch.object(
                rag, "_embed_local", Mock(return_value=[[0.0] * 384])
            ) as local_embed,
            patch.object(adapter.aiohttp, "ClientSession") as http_session,
        ):
            vectors = await rag._embed(["local text"])

        self.assertEqual(vectors, [[0.0] * 384])
        local_embed.assert_called_once_with(["local text"])
        http_session.assert_not_called()

    async def test_local_snapshot_mean_pooling_and_normalization(self):
        tokenizer = FakeTokenizer([[101, 5, 102], [101, 102]])
        hidden = np.array(
            [
                [[1.0, 1.0], [3.0, 0.0], [5.0, 0.0]],
                [[0.0, 2.0], [0.0, 4.0], [100.0, 100.0]],
            ],
            dtype=np.float32,
        )
        encoder = Mock()
        encoder.forward_batch.return_value = SimpleNamespace(
            last_hidden_state=hidden
        )
        modules, download, from_pretrained = self.local_modules(
            "C:/models/minilm", encoder, tokenizer
        )
        rag = adapter._VectorRAG(
            embeddings_url=None,
            model="keisuke-miyako/all-MiniLM-L6-v2-ct2-int8",
            dim=2,
        )
        with patch.dict(sys.modules, modules):
            vectors = await rag._embed(["first", "second"])

        download.assert_called_once_with(
            repo_id="keisuke-miyako/all-MiniLM-L6-v2-ct2-int8"
        )
        from_pretrained.assert_called_once_with("C:/models/minilm")
        modules["ctranslate2"].Encoder.assert_called_once_with(
            "C:/models/minilm", device="cpu"
        )
        tokenizer.calls[0][1]["truncation"] = tokenizer.calls[0][1][
            "truncation"
        ]
        self.assertTrue(tokenizer.calls[0][1]["truncation"])
        self.assertFalse(tokenizer.calls[0][1]["padding"])
        expected_first = np.array([3.0, 1.0 / 3.0])
        expected_first /= np.linalg.norm(expected_first)
        np.testing.assert_allclose(vectors[0], expected_first, rtol=1e-5)
        np.testing.assert_allclose(vectors[1], [0.0, 1.0], rtol=1e-5)
        self.assertEqual(
            encoder.forward_batch.call_args.kwargs["token_type_ids"],
            [[0, 0, 0], [0, 0]],
        )

    async def test_bge_auto_pooling_uses_cls(self):
        tokenizer = FakeTokenizer([[101, 5, 102]])
        hidden = np.array(
            [[[1.0, 1.0], [3.0, 0.0], [100.0, 100.0]]],
            dtype=np.float32,
        )
        encoder = Mock()
        encoder.forward_batch.return_value = SimpleNamespace(
            last_hidden_state=hidden
        )
        modules, _, _ = self.local_modules(
            "C:/models/bge", encoder, tokenizer
        )
        rag = adapter._VectorRAG(
            embeddings_url=None,
            model="jncraton/bge-small-en-ct2-int8",
            dim=2,
        )
        with patch.dict(sys.modules, modules):
            vectors = await rag._embed(["document"])

        np.testing.assert_allclose(
            vectors[0], [2**-0.5, 2**-0.5], rtol=1e-5
        )

    async def test_local_dimension_mismatch_is_actionable(self):
        tokenizer = FakeTokenizer([[101, 102]])
        encoder = Mock()
        encoder.forward_batch.return_value = SimpleNamespace(
            last_hidden_state=np.ones((1, 2, 2), dtype=np.float32)
        )
        modules, _, _ = self.local_modules(
            "C:/models/minilm", encoder, tokenizer
        )
        rag = adapter._VectorRAG(
            embeddings_url=None,
            model="keisuke-miyako/all-MiniLM-L6-v2-ct2-int8",
            dim=384,
        )
        with (
            patch.dict(sys.modules, modules),
            self.assertRaisesRegex(RuntimeError, "EMBEDDINGS_DIM=384.*actual.*2"),
        ):
            await rag._embed(["document"])

    async def test_local_matryoshka_truncates_to_configured_dim(self):
        """A model whose embedding is larger than EMBEDDINGS_DIM is
        truncated to the first dims and renormalized (Matryoshka-style)
        instead of raising."""
        tokenizer = FakeTokenizer([[101, 102]])
        hidden = np.array(
            [[[3.0, 4.0, 5.0, 6.0]]],
            dtype=np.float32,
        )
        encoder = Mock()
        encoder.forward_batch.return_value = SimpleNamespace(
            last_hidden_state=hidden
        )
        modules, _, _ = self.local_modules(
            "C:/models/granite", encoder, tokenizer
        )
        rag = adapter._VectorRAG(
            embeddings_url=None,
            model="jncraton/granite-embedding-125m-english-ct2-int8",
            dim=2,
        )
        with patch.dict(sys.modules, modules):
            vectors = await rag._embed(["document"])

        np.testing.assert_allclose(
            vectors[0], [3 / 5, 4 / 5], rtol=1e-5
        )

    async def test_local_dim_larger_than_model_still_raises(self):
        """EMBEDDINGS_DIM greater than the model output still raises."""
        tokenizer = FakeTokenizer([[101, 102]])
        hidden = np.array(
            [[[1.0, 2.0]]],
            dtype=np.float32,
        )
        encoder = Mock()
        encoder.forward_batch.return_value = SimpleNamespace(
            last_hidden_state=hidden
        )
        modules, _, _ = self.local_modules(
            "C:/models/granite", encoder, tokenizer
        )
        rag = adapter._VectorRAG(
            embeddings_url=None,
            model="jncraton/granite-embedding-125m-english-ct2-int8",
            dim=384,
        )
        with (
            patch.dict(sys.modules, modules),
            self.assertRaisesRegex(RuntimeError, "EMBEDDINGS_DIM=384"),
        ):
            await rag._embed(["document"])

    async def test_smart_crawl_constructs_local_rag_without_a_url(self):
        rag = Mock()
        rag.__aenter__ = AsyncMock(return_value=rag)
        rag.__aexit__ = AsyncMock(return_value=None)
        rag.add_results = AsyncMock()
        rag.rerank = AsyncMock(
            return_value=[
                {
                    "url": "https://example.test/result",
                    "title": "Result",
                    "content": "Content",
                    "score": 0.0,
                }
            ]
        )
        with patch.object(adapter, "_VectorRAG", return_value=rag) as rag_type:
            response = await adapter.SearXAdapter.crawl(
                search_results=[
                    {
                        "url": "https://example.test/result",
                        "title": "Result",
                        "content": "Content",
                    }
                ],
                query="query",
                smart=True,
                embeddings_model="org/local-ct2-model",
            )

        self.assertEqual(response.results[0].url, "https://example.test/result")
        self.assertIsNone(rag_type.call_args.kwargs["embeddings_url"])
        self.assertEqual(rag_type.call_args.kwargs["model"], "org/local-ct2-model")
        self.assertEqual(rag_type.call_args.kwargs["dim"], 384)
        rag.add_results.assert_awaited_once()


class VectorRAGConfigurationTests(IsolatedAsyncioTestCase):
    @staticmethod
    def invoke_main(arguments, environment):
        with (
            patch.object(
                main.sys, "argv", ["easy-searxng-mcp-server", *arguments]
            ),
            patch.dict(os.environ, environment, clear=True),
            patch.object(
                main.SearXAdapter, "configure_searx_adapter"
            ) as configure,
            patch.object(main, "KonnekSearchPort"),
            patch.object(main, "KonnekMCPServer"),
            patch.object(
                main.asyncio,
                "run",
                side_effect=lambda coroutine: coroutine.close(),
            ),
        ):
            main.main()
        return configure.call_args.kwargs["searx_config"]

    async def test_smart_cli_defaults_to_local_model_and_384_dimensions(self):
        config = self.invoke_main(["--smart"], {})
        self.assertTrue(config.smart)
        self.assertIsNone(config.embeddings_url)
        self.assertEqual(
            config.embeddings_model,
            "keisuke-miyako/all-MiniLM-L12-v2-ct2-int8",
        )
        self.assertEqual(config.embeddings_dim, 384)

    async def test_smart_cli_uses_explicit_remote_environment(self):
        config = self.invoke_main(
            ["--smart"],
            {
                "EMBEDDINGS_URL": "openai",
                "EMBEDDINGS_MODEL": "text-embedding-3-small",
                "EMBEDDINGS_DIM": "768",
            },
        )
        self.assertTrue(config.smart)
        self.assertEqual(config.embeddings_url, "openai")
        self.assertEqual(config.embeddings_model, "text-embedding-3-small")
        self.assertEqual(config.embeddings_dim, 768)

    async def test_smart_cli_cloud_profile_uses_jina_endpoint(self):
        # The cloud profile configures its own matched Jina pair; it must
        # survive a usable OpenAI key (no probe, no skip of embeddings).
        config = self.invoke_main(
            ["--smart", "--profile", "cloud"],
            {"OPENAI_API_KEY": "oai_key", "JINA_API_KEY": "jina_test"},
        )
        self.assertTrue(config.smart)
        self.assertEqual(
            config.embeddings_url, "https://api.jina.ai/v1/embeddings"
        )
        self.assertEqual(
            config.embeddings_model, "jina-embeddings-v5.1-omni-nano"
        )
        self.assertEqual(config.embeddings_dim, 768)

    async def test_smart_cli_with_openai_provider_uses_remote_default(self):
        # No endpoint configured anywhere: the OpenAI-compatible endpoint is
        # the default, so the profile's local embeddings are skipped and no
        # local slug is sent to the remote server.
        config = self.invoke_main(
            ["--smart"],
            {"INFERENCE_PROVIDER": "openai", "OPENAI_API_KEY": "oai_key"},
        )
        self.assertTrue(config.smart)
        self.assertIsNone(config.embeddings_url)
        self.assertIsNone(config.embeddings_model)

    async def test_smart_cli_with_local_provider_uses_local_default(self):
        config = self.invoke_main(
            ["--smart"],
            {"INFERENCE_PROVIDER": "local", "OPENAI_API_KEY": "oai_key"},
        )
        self.assertEqual(
            config.embeddings_model,
            "keisuke-miyako/all-MiniLM-L12-v2-ct2-int8",
        )

    async def test_smart_cli_uses_jina_embeddings_url(self):
        config = self.invoke_main(
            ["--smart"],
            {
                "EMBEDDINGS_URL": "https://api.jina.ai/v1/embeddings",
                "EMBEDDINGS_MODEL": "jina-embeddings-v5.1-omni-nano",
                "EMBEDDINGS_DIM": "768",
                "JINA_API_KEY": "jina_test",
            },
        )
        self.assertTrue(config.smart)
        self.assertEqual(
            config.embeddings_url, "https://api.jina.ai/v1/embeddings"
        )
        self.assertEqual(
            config.embeddings_model, "jina-embeddings-v5.1-omni-nano"
        )
        self.assertEqual(config.embeddings_dim, 768)

    async def test_primary_search_port_applies_configured_smart_reranking(self):
        original_results = SearchResultCollection(
            results=[
                SearchResult("First", "https://example.test/first", "one"),
                SearchResult("Second", "https://example.test/second", "two"),
            ]
        )
        http_adapter = Mock()
        http_adapter.search = AsyncMock(return_value=original_results)
        reranked = TavilyResponse(
            results=[
                TavilyResult(
                    title="Second",
                    url="https://example.test/second",
                    content="two",
                )
            ]
        )
        config = adapter.SearXAdapterConfig(
            smart=True,
            embeddings_model="org/local-ct2-model",
            embeddings_dim=384,
        )
        adapter.SearXAdapter.configure_searx_adapter(config)
        try:
            with (
                patch.object(main, "HttpSearchAdapter", return_value=http_adapter),
                patch.object(
                    adapter.SearXAdapter,
                    "crawl",
                    new=AsyncMock(return_value=reranked),
                ) as crawl,
            ):
                port = main.KonnekSearchPort("https://search.example.test")
                result = await port.search(
                    SearchQuery("query"), SearchParameters(max_results=2)
                )
        finally:
            adapter.SearXAdapter.configure_searx_adapter(
                adapter.SearXAdapterConfig()
            )

        self.assertEqual(
            [item.title for item in result.results], ["Second"]
        )
        self.assertTrue(crawl.await_args.kwargs["smart"])
        self.assertEqual(
            crawl.await_args.kwargs["embeddings_model"],
            "org/local-ct2-model",
        )


if __name__ == "__main__":
    unittest.main()
