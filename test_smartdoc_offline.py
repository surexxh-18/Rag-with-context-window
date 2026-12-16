"""Offline unit and Streamlit AppTest checks for SmartDoc (no Gemini key required)."""

import concurrent.futures
import io
import json
import os
import socket
import types as pytypes
import unittest
from unittest.mock import MagicMock, patch

import docx
import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

import app


class TransientError(Exception):
    def __init__(self, status_code: int, message: str = ""):
        super().__init__(message or f"HTTP {status_code}")
        self.status_code = status_code


class FakeResponse:
    def __init__(self, text: str, chunks=None, supports=None):
        self.text = text
        grounding_chunks = [
            pytypes.SimpleNamespace(web=pytypes.SimpleNamespace(uri=u, title=t))
            for u, t in (chunks or [])
        ]
        grounding_supports = [
            pytypes.SimpleNamespace(
                segment=pytypes.SimpleNamespace(end_index=end),
                grounding_chunk_indices=idxs,
            )
            for end, idxs in (supports or [])
        ]
        metadata = pytypes.SimpleNamespace(
            grounding_chunks=grounding_chunks,
            grounding_supports=grounding_supports,
        )
        self.candidates = [pytypes.SimpleNamespace(grounding_metadata=metadata)]


def _fake_stream(text: str, chunks=None, supports=None):
    resp = FakeResponse(text, chunks=chunks, supports=supports)
    mid = max(1, len(text) // 2)
    yield pytypes.SimpleNamespace(text=text[:mid], candidates=[])
    yield pytypes.SimpleNamespace(text=text[mid:], candidates=resp.candidates)


class SmartDocOfflineTests(unittest.TestCase):
    def test_ssrf_rejects_local_multicast_and_nat64(self):
        bad_urls = [
            "http://localhost:8501",
            "http://127.0.0.1",
            "http://224.0.0.1",
            "http://[64:ff9b::1]",
            "http://169.254.169.254/latest/meta-data/",
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(app.LinkFetchError) as ctx:
                    app.validate_public_url(url)
                self.assertEqual(ctx.exception.reason, "address")

    def test_github_readme_only_for_repo_root(self):
        root_urls = app._github_readme_urls("https://github.com/owner/repo")
        self.assertTrue(root_urls)
        self.assertTrue(all("README.md" in u for u in root_urls))
        self.assertEqual(app._github_readme_urls("https://github.com/owner/repo/issues/12"), [])
        self.assertEqual(app._github_readme_urls("https://github.com/owner/repo/blob/main/app.py"), [])

    def test_github_profile_link_notice(self):
        st.session_state.clear()
        app.init_state()
        fake_client = MagicMock()
        fake_client.models.embed_content.return_value = pytypes.SimpleNamespace(
            embeddings=[pytypes.SimpleNamespace(values=[1.0, 0.0])]
        )
        cfg = {"embed_model": "gemini-embedding-001", "chunk": 1000, "overlap": 150}
        with patch("app.validate_public_url", return_value="https://github.com/octocat"), \
             patch("app.fetch_page", return_value={
                 "kind": "link", "text": "Octocat profile bio " * 20, "title": "octocat",
                 "final_url": "https://github.com/octocat", "content_type": "text/html", "status": 200,
             }):
            ok, msg = app.add_link(fake_client, cfg, "https://github.com/octocat")
            self.assertTrue(ok)
            self.assertIn("only the profile page was read, not its repositories", msg)

    def test_docx_extracts_paragraphs_and_tables(self):
        document = docx.Document()
        document.add_paragraph("Intro paragraph")
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Header A"
        table.cell(0, 1).text = "Header B"
        table.cell(1, 0).text = "Cell 1"
        table.cell(1, 1).text = "Cell 2"
        buf = io.BytesIO()
        document.save(buf)

        pages = app.extract_pages("sample.docx", buf.getvalue())
        self.assertEqual(len(pages), 1)
        text = pages[0][1]
        self.assertIn("Intro paragraph", text)
        self.assertIn("Header A | Header B", text)
        self.assertIn("Cell 1 | Cell 2", text)

    def test_grounding_citations_utf8_bytes_and_dedup_mapping(self):
        answer = "Café résumé is great."
        end_bytes = len("Café résumé".encode("utf-8"))
        response = FakeResponse(
            answer,
            chunks=[
                ("https://example.com/a", "Source A"),
                ("https://example.com/a", "Source A dup"),
                ("https://example.com/b", "Source B"),
            ],
            supports=[(end_bytes, [2])],
        )
        cited, web_sources = app.add_grounding_citations(answer, response, base_number=0)
        self.assertEqual(len(web_sources), 2)
        self.assertEqual(web_sources[1]["url"], "https://example.com/b")
        self.assertEqual(cited, "Café résumé [2] is great.")

    def test_model_discovery_filters_special_and_prefers_3_8_flash(self):
        raw = [
            pytypes.SimpleNamespace(name="models/gemini-2.5-flash-image", supported_actions=["generateContent"]),
            pytypes.SimpleNamespace(name="models/gemini-nano-banana-3", supported_actions=["generateContent"]),
            pytypes.SimpleNamespace(name="models/gemini-2.5-pro", supported_actions=["generateContent"]),
            pytypes.SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
            pytypes.SimpleNamespace(name="models/gemma-4-31b-it", supported_actions=["generateContent"]),
            pytypes.SimpleNamespace(name="models/gemini-embedding-2", supported_actions=["embedContent"]),
            pytypes.SimpleNamespace(name="models/gemini-embedding-001", supported_actions=["embedContent"]),
        ]
        client = pytypes.SimpleNamespace(models=pytypes.SimpleNamespace(list=lambda: raw))
        gen, emb = app.discover_gemini_models(client)
        self.assertEqual(set(gen), {"gemini-2.5-pro", "gemini-3.8-flash"})
        ordered_gen = app.model_order(gen)
        self.assertEqual(ordered_gen[0], "gemini-3.8-flash")
        ordered_emb = app.model_order(emb, defaults=app.DEFAULT_EMBEDDING_PREFERENCES)
        self.assertEqual(ordered_emb[0], "gemini-embedding-001")

    def test_busy_model_short_retry_fallback_and_invalid_key_stops(self):
        calls = []

        class BusyModels:
            def generate_content(self, model, contents, config):
                calls.append(model)
                if model == "m1":
                    raise TransientError(503, "503 Service Unavailable")
                return FakeResponse("Recovered answer")

        client = pytypes.SimpleNamespace(models=BusyModels())
        cfg = {"models": ["m1", "m2"], "temperature": 0.2}
        with patch("app.time.sleep", return_value=None):
            text, used_model, _ = app.generate_with_fallback(client, cfg, "hello")
        self.assertEqual(text, "Recovered answer")
        self.assertEqual(used_model, "m2")
        self.assertEqual(calls.count("m1"), 2)  # short retry when fallback exists
        self.assertEqual(calls[-1], "m2")

        # Invalid key stops immediately without trying fallback m2
        invalid_calls = []

        class InvalidKeyModels:
            def generate_content(self, model, contents, config):
                invalid_calls.append(model)
                raise TransientError(401, "API_KEY_INVALID")

        with self.assertRaises(TransientError):
            app.generate_with_fallback(
                pytypes.SimpleNamespace(models=InvalidKeyModels()),
                cfg, "hello",
            )
        self.assertEqual(invalid_calls, ["m1"])

        # retryDelay parsing and 30s cap
        err = TransientError(429, "retryDelay: '45s'")
        self.assertEqual(app._extract_retry_delay(err), 45.0)
        self.assertIn("Regenerate", app.explain(TransientError(503)))

        # Daily quota is not masked by trailing 404 on deprecated model and stops after 3 hits
        quota_calls = []

        class QuotaThen404Models:
            def generate_content(self, model, contents, config):
                quota_calls.append(model)
                if model == "m_deprecated":
                    raise TransientError(404, "NOT_FOUND")
                raise TransientError(429, "RESOURCE_EXHAUSTED daily quota")

        with self.assertRaises(TransientError) as qctx:
            app.generate_with_fallback(
                pytypes.SimpleNamespace(models=QuotaThen404Models()),
                {"models": ["m1", "m2", "m3", "m4", "m_deprecated"], "temperature": 0.2},
                "hello",
            )
        self.assertEqual(qctx.exception.status_code, 429)
        self.assertEqual(quota_calls, ["m1", "m2", "m3"])

    def test_condense_skips_first_question(self):
        client = MagicMock()
        cfg = {"models": ["gemini-3.8-flash"], "temperature": 0.2}
        out = app.condense(client, cfg, [], "What is in the PDF?")
        self.assertEqual(out, "What is in the PDF?")
        client.models.generate_content.assert_not_called()

    def test_summary_question_covers_whole_document(self):
        st.session_state.clear()
        app.init_state()
        st.session_state.chunks = [
            {"doc_id": "d1", "doc": "report.pdf", "page": i + 1, "text": f"Section {i}", "kind": "document", "url": None}
            for i in range(40)
        ]
        st.session_state.emb = np.zeros((40, 2), dtype=np.float32)
        hits = app.retrieve(MagicMock(), {"embed_model": "gemini-embedding-001", "top_k": 5, "min_score": 0.9},
                            "Summarize the PDF")
        indices = [idx for idx, _ in hits]
        self.assertEqual(len(indices), app.MAX_SUMMARY_CHUNKS)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 39)

    def test_concurrent_link_fetches_with_pinned_dns_and_deadline(self):
        class SlowResponse:
            is_redirect = False
            is_permanent_redirect = False
            status_code = 200
            headers = {"Content-Type": "text/plain"}

            def iter_content(self, chunk_size=65536):
                yield b"hello"
                yield b"world"

            def close(self):
                pass

        with patch("app._resolve_public_ips", return_value=("https://example.com", "example.com", 443, ["93.184.216.34"])), \
             patch("app.requests.get", return_value=SlowResponse()), \
             patch("app.time.monotonic", side_effect=[0.0, 0.1, 35.0]):
            with self.assertRaises(app.LinkFetchError) as ctx:
                app._read_http("https://example.com")
            self.assertEqual(ctx.exception.reason, "timeout")

        # Concurrent _PinnedDNS contexts do not corrupt socket.getaddrinfo or leak across threads
        def worker(ip):
            with app._PinnedDNS("example.com", 443, ip):
                res = socket.getaddrinfo("example.com", 443, type=socket.SOCK_STREAM)
                return res[0][4][0]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            ips = ["93.184.216.34", "93.184.216.35", "93.184.216.36", "93.184.216.37"]
            results = list(pool.map(worker, ips))
        self.assertEqual(results, ips)
        self.assertIs(socket.getaddrinfo, app._REAL_GETADDRINFO)

    def test_upload_errors_survive_rerun(self):
        st.session_state.clear()
        app.init_state()

        class BigFile:
            name = "huge.pdf"

            def getvalue(self):
                return b"x" * (app.MAX_FILE_BYTES + 1)

        app.ingest(MagicMock(), [BigFile()], {"embed_model": "gemini-embedding-001", "chunk": 1000, "overlap": 150})
        self.assertEqual(len(st.session_state.upload_feedback), 1)
        self.assertEqual(st.session_state.upload_feedback[0][0], "error")
        self.assertIn("15 MB", st.session_state.upload_feedback[0][1])

    def test_exports_and_remove_doc(self):
        st.session_state.clear()
        app.init_state()
        st.session_state.docs = {
            "d1": {"name": "doc.pdf", "kind": "document", "pages": 2, "passages": 1, "url": None, "image_data": None},
            "d2": {"name": "pic.png", "kind": "image", "pages": 1, "passages": 1, "url": None, "image_data": b"\x89PNG"},
        }
        st.session_state.chunks = [
            {"doc_id": "d1", "doc": "doc.pdf", "page": 1, "text": "alpha", "kind": "document", "url": None},
            {"doc_id": "d2", "doc": "pic.png", "page": None, "text": "red car", "kind": "image", "url": None},
        ]
        st.session_state.emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        st.session_state.messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "answer [1][2][3][4]",
                "sources": [
                    {"n": 1, "kind": "document", "doc": "doc.pdf", "page": 1, "text": "alpha"},
                    {"n": 2, "kind": "link", "doc": "Wiki", "url": "https://en.wikipedia.org", "text": "wiki"},
                    {"n": 3, "kind": "image", "doc": "pic.png", "text": "red car", "image_data": b"\x89PNG"},
                    {"n": 4, "kind": "web", "doc": "Example", "url": "https://example.com", "text": "web"},
                ],
            },
        ]
        md = app.transcript_markdown()
        self.assertIn("**Document:**", md)
        self.assertIn("**Link:**", md)
        self.assertIn("**Image:**", md)
        self.assertIn("**Web:**", md)
        parsed = json.loads(app.transcript_json())
        for src in parsed["messages"][1]["sources"]:
            self.assertNotIn("image_data", src)

        app.remove_doc("d1")
        self.assertNotIn("d1", st.session_state.docs)
        self.assertEqual(len(st.session_state.chunks), 1)
        self.assertEqual(st.session_state.chunks[0]["doc_id"], "d2")
        self.assertEqual(st.session_state.emb.shape, (1, 2))

    def test_missing_and_unreadable_secrets_log_without_contents(self):
        with patch("app.os.path.isfile", return_value=False):
            self.assertEqual(app._secrets_file_status(), ".streamlit/secrets.toml is missing")
        with patch("app.os.path.isfile", return_value=True), \
             patch("builtins.open", side_effect=PermissionError("denied")):
            status = app._secrets_file_status()
            self.assertIn("unreadable", status)
            self.assertIn("PermissionError", status)
            self.assertNotIn("denied", status)

    def test_no_key_screen_via_apptest(self):
        st.cache_resource.clear()
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            at = AppTest.from_file("app.py")
            at.secrets["GEMINI_API_KEY"] = ""
            at.run(timeout=15)
            self.assertEqual(len(at.info), 1)
            self.assertEqual(at.info[0].value, app.UNAVAILABLE_MESSAGE)
            self.assertEqual(len(at.chat_input), 0)

    def test_documents_plus_web_keeps_document_answer_and_partial_stream_uncounted(self):
        st.cache_resource.clear()
        fake_client = MagicMock()
        fake_client.models.list.return_value = [
            pytypes.SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
            pytypes.SimpleNamespace(name="models/gemini-embedding-001", supported_actions=["embedContent"]),
        ]
        fake_client.models.embed_content.return_value = pytypes.SimpleNamespace(
            embeddings=[pytypes.SimpleNamespace(values=[1.0, 0.0])]
        )
        fake_client.models.generate_content.return_value = FakeResponse("What is in notes follow up?")
        fake_client.models.generate_content_stream.side_effect = lambda **kw: _fake_stream(
            "Direct answer from doc [1]"
        )

        with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy-test-key-1"}, clear=False), \
             patch("google.genai.Client", return_value=fake_client):
            at = AppTest.from_file("app.py")
            at.secrets["GEMINI_API_KEY"] = "dummy-test-key-1"
            at.session_state["docs"] = {
                "d1": {"name": "notes.txt", "kind": "document", "pages": 1, "passages": 1, "url": None, "image_data": None}
            }
            at.session_state["chunks"] = [
                {"doc_id": "d1", "doc": "notes.txt", "page": None, "text": "hello world", "kind": "document", "url": None}
            ]
            at.session_state["emb"] = np.array([[1.0, 0.0]], dtype=np.float32)
            at.run(timeout=15)
            at.sidebar.selectbox[0].set_value("Documents + web")
            at.chat_input[0].set_value("What is in notes?").run(timeout=15)
            msgs = at.session_state["messages"]
            self.assertEqual(len(msgs), 2)
            self.assertEqual(msgs[1]["content"], "Direct answer from doc [1]")
            self.assertEqual(msgs[1]["answered_from"], "Documents")
            self.assertEqual(at.session_state["question_count"], 1)

            # Interrupted partial stream must not count and must stay retryable
            def broken_stream(**kw):
                yield pytypes.SimpleNamespace(text="Half answer ", candidates=[])
                raise TransientError(503, "dropped")

            fake_client.models.generate_content_stream.side_effect = broken_stream
            at.chat_input[0].set_value("Follow up?").run(timeout=15)
            self.assertEqual(at.session_state["question_count"], 1)
            self.assertTrue(at.session_state["messages"][-1]["retryable"])
            self.assertIn("Interrupted before finishing", at.session_state["messages"][-1]["content"])

    def test_regenerate_older_failed_message_preserves_latest(self):
        st.cache_resource.clear()
        fake_client = MagicMock()
        fake_client.models.list.return_value = [
            pytypes.SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
            pytypes.SimpleNamespace(name="models/gemini-embedding-001", supported_actions=["embedContent"]),
        ]
        fake_client.models.embed_content.return_value = pytypes.SimpleNamespace(
            embeddings=[pytypes.SimpleNamespace(values=[1.0, 0.0])]
        )
        fake_client.models.generate_content.return_value = FakeResponse("first q")
        fake_client.models.generate_content_stream.side_effect = lambda **kw: _fake_stream(
            "Fixed older answer [1]"
        )

        with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy-test-key-2"}, clear=False), \
             patch("google.genai.Client", return_value=fake_client):
            at = AppTest.from_file("app.py")
            at.secrets["GEMINI_API_KEY"] = "dummy-test-key-2"
            at.session_state["docs"] = {
                "d1": {"name": "notes.txt", "kind": "document", "pages": 1, "passages": 1, "url": None, "image_data": None}
            }
            at.session_state["chunks"] = [
                {"doc_id": "d1", "doc": "notes.txt", "page": None, "text": "hello world", "kind": "document", "url": None}
            ]
            at.session_state["emb"] = np.array([[1.0, 0.0]], dtype=np.float32)
            at.session_state["messages"] = [
                {"role": "user", "content": "first q"},
                {
                    "role": "assistant", "content": "Failed earlier", "sources": [],
                    "answered_from": "", "retryable": True, "question": "first q", "question_id": "qid1",
                },
                {"role": "user", "content": "second q"},
                {
                    "role": "assistant", "content": "Latest good answer", "sources": [],
                    "answered_from": "Documents", "retryable": False, "question": "second q", "question_id": "qid2",
                },
            ]
            at.run(timeout=15)
            regen_btn = next(b for b in at.button if b.key == "regenerate_qid1")
            regen_btn.click().run(timeout=15)
            msgs = at.session_state["messages"]
            self.assertEqual(len(msgs), 4)
            self.assertEqual(msgs[1]["content"], "Fixed older answer [1]")
            self.assertEqual(msgs[3]["content"], "Latest good answer")


if __name__ == "__main__":
    unittest.main()
