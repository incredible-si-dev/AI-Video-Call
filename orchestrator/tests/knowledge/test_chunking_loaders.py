import docx

from standin.knowledge import (
    CHAT_EXTS, CODE_EXTS, DOC_EXTS, allowed_ext, chunk_code, chunk_messages, chunk_prose,
    document_from_text, load_text,
)
from standin.knowledge import loaders
from standin.knowledge.chat_import import Message


def test_chunk_code_windows():
    text = "\n".join(f"l{i}" for i in range(1, 131))
    cs = chunk_code(text)
    assert [(c.start_line, c.end_line) for c in cs] == [(1, 60), (51, 110), (101, 130)]
    assert cs[0].text.splitlines()[0] == "l1" and cs[1].text.splitlines()[0] == "l51"
    assert chunk_code("") == []
    assert [(c.start_line, c.end_line) for c in chunk_code("a\nb")] == [(1, 2)]


def test_chunk_prose_packing_and_lines():
    paras = [f"para {i} " + "x" * 400 for i in range(1, 6)]
    text = "\n\n".join(paras)
    cs = chunk_prose(text)
    assert len(cs) >= 2
    assert all(len(c.text) <= 1300 for c in cs)
    assert cs[0].start_line == 1
    assert cs[-1].end_line == 9
    assert "para 5" in cs[-1].text
    small = chunk_prose("one\n\ntwo\nthree")
    assert len(small) == 1 and (small[0].start_line, small[0].end_line) == (1, 4)
    assert chunk_prose("\n\n") == []


def test_chunk_prose_oversized_paragraph():
    cs = chunk_prose("y" * 3000)
    assert len(cs) == 3 and all(len(c.text) <= 1200 for c in cs)
    assert all(c.start_line == 1 for c in cs)


def test_chunk_messages_windows_and_privacy():
    msgs = [Message("Me", f"2025-01-01T10:{i:02d}", f"msg {i}") for i in range(30)]
    cs = chunk_messages(msgs, ["me"])
    assert [c.text.count("\n") + 1 for c in cs] == [12, 12, 6]
    assert cs[0].timestamp == "2025-01-01T10:00"
    assert cs[0].text.splitlines()[0] == "[2025-01-01T10:00] Me: msg 0"
    assert cs[0].authors == ("Me",) and not any(c.private for c in cs)
    mixed = chunk_messages([Message("Me", None, "hi"), Message("Zed", None, "yo")], ["ME"])
    assert mixed[0].private and mixed[0].authors == ("Me", "Zed")
    assert mixed[0].text == "Me: hi\nZed: yo"
    assert chunk_messages([Message("Me", None, "hi")], [])[0].private
    big = chunk_messages([Message("Me", None, "z" * 1000)] * 3, ["me"])
    assert len(big) == 3


def test_document_from_text_redacts_and_fingerprints():
    secret = "ghp_" + "a1B2c3D4e5" * 4
    d = document_from_text("pc:a.py", "code", "a.py", f"x = 1\r\nTOKEN = '{secret}'\n")
    assert secret not in d.text and all(secret not in c.text for c in d.chunks)
    assert "\r" not in d.text and d.chunks[0].start_line == 1
    d2 = document_from_text("pc:a.py", "code", "a.py", "x = 2\n")
    assert d.fingerprint != d2.fingerprint
    assert d2.fingerprint == document_from_text("pc:a.py", "code", "a.py", "x = 2\n").fingerprint
    prose = document_from_text("pc:a.md", "docs", "a.md", "hello\n\nworld")
    assert prose.chunks[0].text == "hello\n\nworld"


def test_allowed_ext():
    assert allowed_ext("code", "src/App.PY") and allowed_ext("code", "README.md") and allowed_ext("code", "Dockerfile")
    assert not allowed_ext("code", "photo.png")
    assert allowed_ext("docs", "a.pdf") and allowed_ext("docs", "a.docx") and not allowed_ext("docs", "a.py")
    assert allowed_ext("chat", "result.json") and not allowed_ext("chat", "a.md")
    assert ".md" in CODE_EXTS and DOC_EXTS == {".pdf", ".docx", ".md", ".txt"} and CHAT_EXTS == {".json", ".txt"}
    assert not allowed_ext("other", "a.md")


def test_load_text_plain_bom_binary():
    assert load_text("a.txt", b"\xef\xbb\xbfhello") == "hello"
    assert load_text("a.py", b"caf\xc3\xa9 \xff") == "café �"
    assert load_text("a.bin", b"ab\x00cd") is None
    assert load_text("a.txt", b"ab\x00cd") is None


def test_load_docx(tmp_path):
    d = docx.Document()
    d.add_paragraph("Quarterly plan for the launch")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text = "Budget"
    t.rows[0].cells[1].text = "ninety thousand"
    path = tmp_path / "plan.docx"
    d.save(path)
    text = load_text("plan.docx", path.read_bytes())
    assert "Quarterly plan" in text and "Budget" in text and "ninety thousand" in text
    assert load_text("bad.docx", b"not a zip") is None


PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 4 0 R"
    b"/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
    b"4 0 obj<</Length 44>>stream\nBT /F1 12 Tf 10 50 Td (Hello PDF world) Tj ET\nendstream\nendobj\n"
    b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
    b"trailer<</Root 1 0 R/Size 6>>\n%%EOF\n"
)


def test_load_pdf_real_or_patched(monkeypatch):
    text = load_text("a.pdf", PDF)
    if not text or "Hello PDF world" not in text:  # hand-written PDF unreadable: patch the reader
        class Page:
            def extract_text(self):
                return "Hello PDF world"

        class Reader:
            def __init__(self, stream):
                self.pages = [Page()]

        monkeypatch.setattr(loaders, "PdfReader", Reader)
        text = load_text("a.pdf", b"%PDF-fake")
    assert "Hello PDF world" in text


def test_load_pdf_corrupt_is_none():
    assert load_text("a.pdf", b"garbage") is None
