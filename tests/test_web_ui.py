from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.index import Index
from app.api.main import create_app
from app.config import Settings


class Encoder:
    def documents(self, texts: list[str]) -> list[list[float]]:
        return [self.query(text) for text in texts]

    def query(self, question: str) -> list[float]:
        return [1.0, 0.0]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    cfg = Settings(
        raw_dir=tmp_path / "raw", chunks_path=tmp_path / "chunks.jsonl",
        qdrant_url=None, qdrant_path=tmp_path / "db",
        openai_api_key=None, anthropic_api_key=None,
    )
    with TestClient(create_app(cfg, Index(cfg, Encoder()))) as test:
        yield test


def test_shell_and_assets(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert 'id="composer"' in page.text and 'id="sources"' in page.text
    for path in ("/static/app.js", "/static/styles.css", "/docs", "/health"):
        assert client.get(path).status_code == 200


@pytest.mark.parametrize("name", ["bad.exe", "../escape.md", "con.md", "bad.markdown"])
def test_upload_rejects_unsafe_names(client: TestClient, name: str) -> None:
    assert client.post("/upload", files={"file": (name, "data")}).status_code == 422
    assert client.get("/documents").json() == []


def test_upload_index_and_query(client: TestClient, tmp_path: Path) -> None:
    assert client.get("/documents").json() == []
    old = tmp_path / "raw" / "old.md"
    old.parent.mkdir()
    old.write_text("# Old\nAnother document.", encoding="utf-8")
    files = {"file": ("guide.md", "# Retention\nAudit logs are stored for ninety days.")}
    assert client.post("/upload", files=files).status_code == 200
    assert client.post("/upload", files=files).status_code == 409
    assert old.read_text(encoding="utf-8") == "# Old\nAnother document."
    response = client.get("/documents")
    assert response.status_code == 200
    assert response.json() == [
        {"doc_id": "old", "title": "Old", "chunk_count": 1},
        {"doc_id": "guide", "title": "Retention", "chunk_count": 1},
    ]
    answer = client.post("/query", json={
        "question": "How are audit logs stored?", "mode": "bm25", "allow_excerpt": True,
    }).json()
    assert answer["local_excerpt"] and answer["citation_valid"]
    assert "[1]" in answer["answer"] and answer["citations"][0]["doc_id"] == "guide"


def test_workspace_controls(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    for control in ("library", "new", "all-docs", "drop", "mode", "theme", "quick-actions",
                    "starters", "composer", "stop", "toggle-sources", "sources", "cards"):
        assert f'id="{control}"' in response.text
    assert 'aria-controls="sources"' in response.text
    assert 'aria-controls="library"' in response.text


@pytest.mark.parametrize(("asset", "content"), [
    ("styles.css", ("[data-theme=dark]", "--accent", "#sources")),
    ("app.js", ("AbortController", "Developer details", "localStorage", "renderMarkdown")),
    ("markdown.js", ("renderMarkdown", "createTHead", "citation(")),
])
def test_workspace_assets(client: TestClient, asset: str, content: tuple[str, ...]) -> None:
    url = f"/static/{asset}"
    assert url in client.get("/").text
    response = client.get(url)
    assert response.status_code == 200
    assert all(token in response.text for token in content)
    if asset.endswith(".js"):
        assert "innerHTML" not in response.text
        assert "insertAdjacentHTML" not in response.text

