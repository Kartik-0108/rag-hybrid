from concurrent.futures import ThreadPoolExecutor
from threading import Event

from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from app.api.index import Index
from app.api.main import create_app
from app.config import Settings


def test_greeting_and_document_question_during_indexing() -> None:
    started, finish = Event(), Event()

    class SlowIndex(Index):
        def rebuild(self, files: list[UploadFile] | None = None) -> int:
            started.set()
            assert finish.wait(timeout=10)
            return 1

    cfg = Settings(_env_file=None)
    with TestClient(create_app(cfg, SlowIndex(cfg))) as client, ThreadPoolExecutor() as pool:
        upload = pool.submit(client.post, "/upload", files={"file": ("example.md", "Example")})
        try:
            assert started.wait(timeout=5)
            for message in ("hi", "Hello there!"):
                reply = client.post("/query", json={"question": message}).json()
                assert reply["greeting"] and not reply["abstained"]
                assert reply["timings"]["retrieval_ms"] == 0
                assert not reply["citations"]
            busy = client.post("/query", json={"question": "Hi, what is caching?"})
            assert busy.status_code == 503
            assert "Retry" in busy.json()["detail"]
        finally:
            finish.set()
        assert upload.result().status_code == 200
