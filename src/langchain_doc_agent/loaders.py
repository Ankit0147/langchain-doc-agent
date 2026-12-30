"""Document loaders producing LangChain ``Document`` objects.

- ``.txt`` / ``.md``: LangChain Community's ``TextLoader`` when available,
  otherwise a plain UTF-8 read (same output shape).
- ``.pdf``: LangChain Community's ``PyPDFLoader`` (backed by ``pypdf``),
  one ``Document`` per page. If neither is installed, loading a PDF raises
  a clear ``LoaderError`` telling you what to install -- it never silently
  returns empty text.

Every document's metadata carries ``source`` (file name only, never an
absolute path) and, for PDFs, ``page`` (1-based) so answers can cite them.
"""

from __future__ import annotations

import warnings
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_SUFFIXES = (".txt", ".md", ".markdown", ".pdf")


class LoaderError(RuntimeError):
    """Raised when a file cannot be loaded (unsupported type, missing dep)."""


def load_text(name: str, text: str) -> list[Document]:
    """Wrap raw text (e.g. from an API request) as a single Document."""
    if not text.strip():
        raise LoaderError("document text is empty")
    return [Document(page_content=text, metadata={"source": name})]


def _load_text_file(path: Path) -> list[Document]:
    try:
        with warnings.catch_warnings():
            # langchain-community is sunset upstream; the loader itself works.
            warnings.simplefilter("ignore")
            from langchain_community.document_loaders import TextLoader

        docs = TextLoader(str(path), encoding="utf-8").load()
    except ImportError:
        docs = [
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={"source": str(path)},
            )
        ]
    for doc in docs:
        doc.metadata["source"] = path.name
    return [d for d in docs if d.page_content.strip()]


def _load_pdf(path: Path) -> list[Document]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from langchain_community.document_loaders import PyPDFLoader

        docs = PyPDFLoader(str(path)).load()
    except ImportError:
        docs = _load_pdf_with_pypdf(path)
    normalised: list[Document] = []
    for doc in docs:
        if not doc.page_content.strip():
            continue
        page = doc.metadata.get("page")
        normalised.append(
            Document(
                page_content=doc.page_content,
                metadata={
                    "source": path.name,
                    # PyPDFLoader pages are 0-based; citations read better 1-based.
                    "page": int(page) + 1 if isinstance(page, int) else page,
                },
            )
        )
    if not normalised:
        raise LoaderError(f"no extractable text found in {path.name!r} (scanned PDF?)")
    return normalised


def _load_pdf_with_pypdf(path: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise LoaderError(
            "PDF support needs pypdf (and langchain-community): "
            "pip install pypdf langchain-community"
        ) from exc
    reader = PdfReader(str(path))
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": path.name, "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]


def load_file(path: str | Path) -> list[Document]:
    """Load one .txt/.md/.pdf file into LangChain Documents."""
    p = Path(path)
    if not p.is_file():
        raise LoaderError(f"file not found: {p}")
    suffix = p.suffix.lower()
    if suffix in (".txt", ".md", ".markdown"):
        docs = _load_text_file(p)
    elif suffix == ".pdf":
        docs = _load_pdf(p)
    else:
        raise LoaderError(
            f"unsupported file type {suffix!r}; supported: {', '.join(SUPPORTED_SUFFIXES)}"
        )
    if not docs:
        raise LoaderError(f"no text extracted from {p.name!r}")
    return docs


def load_directory(directory: str | Path) -> list[Document]:
    """Load every supported file in a directory (non-recursive, sorted)."""
    d = Path(directory)
    if not d.is_dir():
        raise LoaderError(f"directory not found: {d}")
    docs: list[Document] = []
    for path in sorted(d.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            docs.extend(load_file(path))
    return docs
