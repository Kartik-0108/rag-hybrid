"""Stage validated uploads next to the raw files until the new index is ready."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from filecmp import cmp
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import UploadFile


def validate_doc_id(doc_id: str) -> None:
    # Full ingestion also supports IDs relative to nested directories.
    for part in doc_id.split("/"):
        if (not part or part.endswith((" ", ".")) or "\\" in part or ":" in part
                or any(ord(c) < 32 for c in part)
                or re.match(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9]) *(?:\.|$)", part, re.I)):
            raise ValueError("Invalid document ID")


@contextmanager
def staged_removal(raw: Path, doc_id: str) -> Iterator[None]:
    """Keep the source recoverable until the new JSONL snapshot is published."""
    validate_doc_id(doc_id)
    folder = raw.resolve()
    for part in doc_id.split("/")[:-1]:
        folder /= part
        if folder.is_symlink() or folder.is_junction():
            raise ValueError("Invalid document directory")
    matches = [
        path for path in folder.iterdir()
        if path.stem == doc_id.split("/")[-1] and path.suffix.lower() in {".pdf", ".md", ".markdown"}
    ] if folder.is_dir() else []
    if not matches:
        # An indexed document can outlive its raw file.
        yield
        return
    path = matches[0]
    if (len(matches) != 1 or path.is_symlink() or not path.is_file()
            or not path.resolve().is_relative_to(raw.resolve())):
        raise ValueError("Unsafe or ambiguous document source")
    with TemporaryDirectory(dir=folder) as work:
        backup = Path(work) / "source.bak"
        path.replace(backup)
        try:
            yield
        except BaseException:
            backup.replace(path)
            raise


@contextmanager
def staged_uploads(raw: Path, files: list[UploadFile]) -> Iterator[list[Path]]:
    remaining = 25 * 1024 * 1024
    with TemporaryDirectory(dir=raw) as work:
        paths: list[Path] = []
        seen: set[str] = set()
        for upload in files:
            name = upload.filename or ""
            if not re.fullmatch(r"[\w -][\w .-]{0,180}\.(pdf|md|markdown)", name, re.I):
                raise ValueError("Invalid upload name")
            if re.match(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9]) *\.", name, re.I):
                raise ValueError("Invalid upload name")
            path = Path(work) / name
            if path.stem.casefold() in seen:
                raise ValueError("Duplicate document ID in upload")
            seen.add(path.stem.casefold())
            with path.open("xb") as stream:
                while block := upload.file.read(1024 * 1024):
                    remaining -= len(block)
                    if remaining < 0:
                        raise ValueError("Upload too large")
                    if path.suffix.lower() != ".pdf" and b"\x00" in block:
                        raise ValueError("Binary Markdown file")
                    stream.write(block)
                if stream.tell() == 0:
                    raise ValueError("Empty document")
            dest = raw / name
            if dest.is_symlink():
                raise ValueError("Invalid upload destination")
            if dest.exists() and cmp(dest, path, shallow=False):
                raise FileExistsError(name)
            paths.append(path)
        yield paths


@contextmanager
def publish_files(raw: Path, paths: list[Path]) -> Iterator[None]:
    """Undo raw file replacements if the JSONL commit fails."""
    saved: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        for path in paths:
            for old in raw.iterdir():
                if old.stem == path.stem and old.suffix.lower() in {".pdf", ".md", ".markdown"}:
                    if not old.is_file() or old.is_symlink():
                        raise ValueError("Invalid upload destination")
                    backup = path.parent / f"{len(saved)}.bak"
                    old.replace(backup)
                    saved.append((old, backup))
            dest = raw / path.name
            path.replace(dest)
            installed.append(dest)
        yield
    except Exception:
        for dest in installed:
            dest.unlink(missing_ok=True)
        for old, backup in saved:
            backup.replace(old)
        raise
