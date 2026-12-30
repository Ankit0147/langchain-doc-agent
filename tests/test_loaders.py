import pytest

from langchain_doc_agent import loaders


def test_load_text_wraps_document():
    docs = loaders.load_text("notes.md", "Hello LangChain world.")
    assert len(docs) == 1
    assert docs[0].page_content == "Hello LangChain world."
    assert docs[0].metadata["source"] == "notes.md"


def test_load_text_rejects_empty():
    with pytest.raises(loaders.LoaderError):
        loaders.load_text("notes.md", "   ")


def test_load_markdown_file(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("# Guide\n\nChunking splits long documents.\n", encoding="utf-8")
    docs = loaders.load_file(path)
    assert docs and "Chunking" in docs[0].page_content
    # Citation source is the file name, never an absolute path.
    assert docs[0].metadata["source"] == "guide.md"


def test_load_txt_file(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Vector stores index embeddings.", encoding="utf-8")
    docs = loaders.load_file(path)
    assert docs[0].metadata["source"] == "notes.txt"


def test_load_unsupported_suffix(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b,c", encoding="utf-8")
    with pytest.raises(loaders.LoaderError, match="unsupported"):
        loaders.load_file(path)


def test_load_missing_file(tmp_path):
    with pytest.raises(loaders.LoaderError, match="not found"):
        loaders.load_file(tmp_path / "nope.md")


def test_load_directory_skips_unsupported(tmp_path):
    (tmp_path / "a.md").write_text("Alpha document about retrieval.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Beta document about embeddings.", encoding="utf-8")
    (tmp_path / "c.json").write_text("{}", encoding="utf-8")
    docs = loaders.load_directory(tmp_path)
    assert sorted(d.metadata["source"] for d in docs) == ["a.md", "b.txt"]


def _minimal_pdf(text: str) -> bytes:
    """Build a valid one-page PDF with extractable text (no dependencies)."""
    stream = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


def test_load_pdf_extracts_text_with_page(tmp_path):
    pytest.importorskip("pypdf")
    path = tmp_path / "paper.pdf"
    path.write_bytes(_minimal_pdf("LangChain retrieval augmented generation"))
    docs = loaders.load_file(path)
    assert len(docs) == 1
    assert "LangChain" in docs[0].page_content
    assert docs[0].metadata["source"] == "paper.pdf"
    assert docs[0].metadata["page"] == 1  # 1-based for citations
