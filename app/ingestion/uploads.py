"""Stage validated uploads next to the raw files until the new index is ready."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from filecmp import cmp
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import UploadFile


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
