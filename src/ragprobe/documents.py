"""Reading documents page by page."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path, PurePosixPath

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from ragprobe.errors import ConfigError

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class Page:
    """The text of one page. Text files use form feeds as page breaks."""

    source: str
    number: int
    text: str


def source_key(source: str) -> str:
    """Compare sources by file name only, so ``docs/A.pdf`` and ``a.pdf`` match."""
    return PurePosixPath(source.replace("\\", "/")).name.casefold()


def read_pages(docs_dir: Path) -> Iterator[Page]:
    """Yield every page of every supported file below a directory."""
    if not docs_dir.is_dir():
        raise ConfigError(f"Documents folder not found: {docs_dir}")
    paths = sorted(p for p in docs_dir.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not paths:
        raise ConfigError(f"No .pdf, .txt or .md files in {docs_dir}")
    for path in paths:
        for number, text in enumerate(_page_texts(path), start=1):
            yield Page(source=path.name, number=number, text=text)


def _page_texts(path: Path) -> list[str]:
    try:
        if path.suffix.lower() == ".pdf":
            return [page.extract_text() for page in PdfReader(path).pages]
        return path.read_text(encoding="utf-8-sig").split("\f")
    except (OSError, UnicodeDecodeError, PyPdfError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc


class DocumentStore:
    """Looks up the original text of a page, reading the files on first use."""

    def __init__(self, docs_dir: Path) -> None:
        self.docs_dir = docs_dir

    @cached_property
    def _pages(self) -> dict[str, dict[int, str]]:
        pages: dict[str, dict[int, str]] = {}
        for page in read_pages(self.docs_dir):
            file_pages = pages.setdefault(source_key(page.source), {})
            # Files with the same name in different folders cannot be told apart.
            file_pages[page.number] = f"{file_pages.get(page.number, '')}\n{page.text}"
        return pages

    def load(self) -> None:
        """Read the files now, so problems surface before a run starts."""
        _ = self._pages

    def text(self, source: str, page: int | None) -> str | None:
        """Return the text of a page, or of the whole file when no page is given."""
        file_pages = self._pages.get(source_key(source))
        if file_pages is None:
            return None
        if page is None:
            return "\n".join(file_pages.values())
        return file_pages.get(page)
