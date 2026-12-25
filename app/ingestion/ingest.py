import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

from app.config import settings_for_run
from app.ingestion.chunker import chunk_sections
from app.ingestion.loader import load_sections
from app.ingestion.schemas import DocumentChunk


def chunks_for_uploads(paths: Iterable[Path]) -> list[DocumentChunk]:
    return [chunk for path in paths for chunk in chunk_sections(load_sections(path, path.stem))]


def stage_chunks(
    current: Path, pending: Path, incoming: list[DocumentChunk], replaced: set[str],
) -> None:
    """Preserve unchanged JSONL records verbatim and publish via atomic replace."""
    if current.exists() and not replaced:
        copyfile(current, pending)
    elif current.exists():
        with current.open("rb") as source, pending.open("wb") as out:
            for line in source:
                if line.strip() and json.loads(line)["doc_id"] not in replaced:
                    out.write(line)
    with pending.open("a+b") as stream:
        if stream.tell():
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
        for chunk in incoming:
            stream.write(chunk.model_dump_json().encode("utf-8") + b"\n")


def ingest(raw: Path, output: Path) -> int:
    files = sorted(p for p in raw.rglob("*") if p.is_file()
                   and p.suffix.lower() in {".pdf", ".md", ".markdown"})
    if not files:
        raise ValueError(f"No PDF or Markdown files found under {raw}")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    count = 0
    with NamedTemporaryFile("w", dir=output.parent, encoding="utf-8", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with pending.open("w", encoding="utf-8") as stream:
            for path in files:
                doc_id = path.relative_to(raw).with_suffix("").as_posix()
                if doc_id in seen:
                    raise ValueError(f"Duplicate document ID: {doc_id}")
                seen.add(doc_id)
                for chunk in chunk_sections(load_sections(path, doc_id)):
                    stream.write(chunk.model_dump_json() + "\n")
                    count += 1
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return count


def read_chunks(path: Path) -> list[DocumentChunk]:
    with path.open(encoding="utf-8") as stream:
        chunks = [DocumentChunk.model_validate_json(line) for line in stream if line.strip()]
    if not chunks or len({c.chunk_id for c in chunks}) != len(chunks):
        raise ValueError("Expected a nonempty corpus with unique chunk IDs")
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    config = settings_for_run(args.sample)
    count = ingest(config.raw_dir, config.chunks_path)
    print(json.dumps({"chunks": count, "output": str(config.chunks_path)}))


if __name__ == "__main__":
    main()

