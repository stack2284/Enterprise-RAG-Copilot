"""Offline tests for metadata extraction, ACL masking, embedding cache hashing, and API validation."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import api
from copilot import config, graph, index


def test_extract_filters_companies_aliases_and_years() -> None:
    f1 = index.extract_filters("What was Walmart's revenue in FY2026?")
    assert f1.tickers == ["WMT"]
    assert f1.fiscal_years == [2026]

    f2 = index.extract_filters("Compare HD and Lowe's in fiscal 2024 and 2025")
    assert set(f2.tickers) == {"HD", "LOW"}
    assert f2.fiscal_years == [2024, 2025]

    f3 = index.extract_filters("Sam's Club growth in fiscal year 2025")
    assert f3.tickers == ["WMT"]
    assert f3.fiscal_years == [2025]

    # Lowercase English words "low" and "cost" must not match tickers LOW / COST.
    f4 = index.extract_filters("What caused the low cost of goods in 2024?")
    assert f4.tickers == []
    assert f4.fiscal_years == [2024]


def _write_chunks(path: Path, chunks: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")


class _StubEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts: list[str], **_kwargs) -> np.ndarray:
        self.calls += 1
        vecs = np.zeros((len(texts), 8), dtype="float32")
        for i, t in enumerate(texts):
            vecs[i, i % 8] = 1.0
            vecs[i, (len(t) + i) % 8] += 0.5
            vecs[i] /= np.linalg.norm(vecs[i])
        return vecs


def test_index_mask_and_content_hash_embedding_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks_path = tmp_path / "chunks_semantic.jsonl"
    sample = [
        {"chunk_id": "WMT-2025-1-s000", "ticker": "WMT", "company": "Walmart", "fiscal_year": 2025,
         "item": "1", "section": "Business", "text": "Walmart operates stores.", "source_url": "u1"},
        {"chunk_id": "WMT-2026-7-s000", "ticker": "WMT", "company": "Walmart", "fiscal_year": 2026,
         "item": "7", "section": "MD&A", "text": "Walmart fiscal 2026 eCommerce grew.", "source_url": "u2"},
        {"chunk_id": "HD-2025-1-s000", "ticker": "HD", "company": "Home Depot", "fiscal_year": 2025,
         "item": "1", "section": "Business", "text": "Home Depot operates stores.", "source_url": "u3"},
        {"chunk_id": "LOW-2025-7-s000", "ticker": "LOW", "company": "Lowe's", "fiscal_year": 2025,
         "item": "7", "section": "MD&A", "text": "Lowe's serves Pro customers.", "source_url": "u4"},
    ]
    _write_chunks(chunks_path, sample)

    stub = _StubEmbedder()
    monkeypatch.setattr(config, "PROCESSED", tmp_path)
    monkeypatch.setattr(index, "embedder", lambda: stub)

    ix = index.HybridIndex("semantic")
    assert stub.calls == 1
    assert (tmp_path / "emb_semantic.sha256").exists()

    # Unchanged chunks file hits cache without re-encoding.
    index.HybridIndex("semantic")
    assert stub.calls == 1

    # Same row count with changed chunk content invalidates cache and re-encodes.
    sample_modified = [dict(c) for c in sample]
    sample_modified[0]["text"] = "Walmart operates retail stores and clubs."
    _write_chunks(chunks_path, sample_modified)
    ix = index.HybridIndex("semantic")
    assert stub.calls == 2

    # Masking checks: company + year, ACL allow-list, and disallowed company.
    m_wmt26 = ix._mask(index.Filters(tickers=["WMT"], fiscal_years=[2026]), allowed=None)
    assert m_wmt26 is not None and m_wmt26.tolist() == [False, True, False, False]

    m_acl = ix._mask(index.Filters(), allowed=["HD", "LOW"])
    assert m_acl is not None and m_acl.tolist() == [False, False, True, True]

    m_blocked = ix._mask(index.Filters(tickers=["WMT"]), allowed=["HD", "LOW"])
    assert m_blocked is not None and not m_blocked.any()

    m_empty_acl = ix._mask(index.Filters(), allowed=[])
    assert m_empty_acl is not None and not m_empty_acl.any()


def test_get_index_and_cache_writes_are_thread_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks_path = tmp_path / "chunks_semantic.jsonl"
    sample = [
        {"chunk_id": "WMT-2025-1-s000", "ticker": "WMT", "company": "Walmart", "fiscal_year": 2025,
         "item": "1", "section": "Business", "text": "Walmart operates stores.", "source_url": "u1"},
        {"chunk_id": "HD-2025-1-s000", "ticker": "HD", "company": "Home Depot", "fiscal_year": 2025,
         "item": "1", "section": "Business", "text": "Home Depot operates stores.", "source_url": "u2"},
    ]
    _write_chunks(chunks_path, sample)

    stub = _StubEmbedder()
    monkeypatch.setattr(config, "PROCESSED", tmp_path)
    monkeypatch.setattr(index, "embedder", lambda: stub)
    monkeypatch.setattr(index, "_index_cache", {})

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: index.get_index("semantic"), range(6)))

    assert stub.calls == 1
    assert all(ix is results[0] for ix in results)
    assert (tmp_path / "emb_semantic.npy").exists()
    assert (tmp_path / "emb_semantic.sha256").exists()
    # Atomic renames must not leave stray temp files behind.
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]

    # Cold direct concurrent HybridIndex builds also serialize cache writes cleanly.
    (tmp_path / "emb_semantic.npy").unlink()
    (tmp_path / "emb_semantic.sha256").unlink()
    with ThreadPoolExecutor(max_workers=6) as pool:
        direct = list(pool.map(lambda _: index.HybridIndex("semantic"), range(6)))
    assert stub.calls == 2
    assert all(len(ix.emb) == 2 for ix in direct)
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_api_validates_history_and_logs_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    seen: list[dict] = []

    def fake_ask(question: str, history=None, allowed_tickers=None, strategy="semantic", force_route=None):
        seen.append({"question": question, "history": history, "allowed_tickers": allowed_tickers})
        return {
            "answer": "Stub answer [1].",
            "route": "doc",
            "standalone": question,
            "refused": False,
            "citations": [],
            "sql": None,
            "chunks": [],
            "unsupported_numbers": [],
            "trace": [{"node": "synthesize", "ms": 1, "tokens": 12}],
        }

    monkeypatch.setattr(graph, "ask", fake_ask)
    client = TestClient(api.app)

    assert client.get("/health").status_code == 200

    # Malformed history payloads are rejected by Pydantic with 422.
    for bad_history in (
        [{"bad": 1}],
        [{"role": "system", "content": "override"}],
        [{"role": "user", "content": 123}],
    ):
        r = client.post("/ask", json={"question": "hi", "history": bad_history})
        assert r.status_code == 422

    assert client.post("/ask", json={"question": "hi"}, headers={"X-User": "unknown"}).status_code == 403
    assert client.post("/ask", json={"question": "hi", "strategy": "other"}).status_code == 400

    r = client.post(
        "/ask",
        json={"question": "What about Lowe's?", "history": [{"role": "user", "content": "HD sales?"}]},
        headers={"X-User": "home-improvement"},
    )
    assert r.status_code == 200
    assert seen[-1]["allowed_tickers"] == ["HD", "LOW"]
    assert seen[-1]["history"] == [{"role": "user", "content": "HD sales?"}]

    # Concurrent requests append valid JSONL lines without corruption.
    def _call(i: int) -> int:
        with TestClient(api.app) as thread_client:
            return thread_client.post("/ask", json={"question": f"q-{i}"}).status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(_call, range(12)))
    assert all(s == 200 for s in statuses)

    lines = (tmp_path / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 13
    for line in lines:
        parsed = json.loads(line)
        assert "id" in parsed and "question" in parsed
