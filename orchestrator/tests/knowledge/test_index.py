import numpy as np

from standin.knowledge import HashEmbedder, KnowledgeIndex, document_from_text
from standin.knowledge.types import Chunk, Document


def doc(path, text, source="docs", title=None):
    return document_from_text(path, source, title or path.rsplit("/", 1)[-1], text)


CAKE = "The cake recipe needs flour, sugar and three eggs. Bake for forty minutes."
CODE = "def parse_config(path):\n    return load_yaml(path)\n"


def test_relevant_found_unrelated_empty(index):
    index.upsert(doc("pc:notes/cake.md", CAKE))
    index.upsert(doc("pc:notes/trip.md", "Flights to Lisbon leave on Tuesday morning from terminal two."))
    hits = index.search("how many eggs for the cake recipe")
    assert hits and hits[0].path == "pc:notes/cake.md"
    assert index.search("quantum chromodynamics lagrangian") == []


def test_empty_and_stopword_queries(index):
    index.upsert(doc("pc:a.md", CAKE))
    assert index.search("") == []
    assert index.search("   ") == []
    assert index.search("the and of to is") == []


def test_identifier_matching(index):
    index.upsert(doc("github:o/r/app.py", CODE, source="code"))
    index.upsert(doc("github:o/r/camel.js", "function parseConfig(p) { return readFile(p); }", source="code"))
    for q in ("parseConfig", "parse_config", "parse config"):
        paths = {h.path for h in index.search(q)}
        assert paths == {"github:o/r/app.py", "github:o/r/camel.js"}, q


def test_sources_filter(index):
    index.upsert(doc("pc:a.md", CAKE, source="docs"))
    index.upsert(doc("github:o/r/cake.py", "# cake recipe eggs flour sugar", source="code"))
    assert {h.source for h in index.search("cake recipe eggs")} == {"docs", "code"}
    assert {h.source for h in index.search("cake recipe eggs", sources=["code"])} == {"code"}
    assert index.search("cake recipe eggs", sources=[]) == []
    assert index.search("cake recipe eggs", sources=["chat"]) == []


def test_upsert_skip_replace_delete(index):
    d = doc("pc:a.md", CAKE)
    assert index.upsert(d) is True
    assert index.upsert(d) is False
    assert index.fingerprint("pc:a.md") == d.fingerprint
    d2 = doc("pc:a.md", "Totally different text about gardening tomatoes and basil.")
    assert d2.fingerprint != d.fingerprint
    assert index.upsert(d2) is True
    assert index.search("cake recipe eggs") == []
    assert index.search("gardening tomatoes")[0].path == "pc:a.md"
    assert index.stats()["chunks"] == 1
    index.delete("pc:a.md")
    assert index.fingerprint("pc:a.md") is None
    assert index.search("gardening tomatoes") == []
    assert index.stats()["chunks"] == 0
    assert index.paths() == []


def test_paths_prefix_and_stats(index):
    index.upsert(doc("pc:a.md", CAKE))
    index.upsert(doc("server:x/b.md", CAKE))
    assert index.paths("pc:") == ["pc:a.md"]
    s = index.stats()
    assert s["docs"] == 2 and s["code"] == 0 and s["chunks"] == 2


def test_read_with_line_range(index):
    text = "\n".join(f"line {i}" for i in range(1, 11))
    index.upsert(doc("pc:a.md", text))
    assert index.read("pc:a.md") == text
    assert index.read("pc:a.md", 3, 5) == "line 3\nline 4\nline 5"
    assert index.read("pc:a.md", 9) == "line 9\nline 10"
    assert index.read("pc:a.md", None, 2) == "line 1\nline 2"
    assert index.read("pc:a.md", 50, 60) == ""
    assert index.read("pc:missing") is None


def test_fts_query_safety(index):
    index.upsert(doc("pc:a.md", "foo and bar are placeholder names, near each other"))
    for q in ['"foo" OR (bar* NEAR', "foo AND NOT", "'; DROP TABLE chunks; --", 'col:foo "', "*", "NEAR(foo bar)"]:
        index.search(q)  # must not raise
    assert index.search('"foo" OR (bar* NEAR')[0].path == "pc:a.md"


def test_embedder_change_wipes(tmp_path):
    p = tmp_path / "i.sqlite"
    a = KnowledgeIndex(p, HashEmbedder(256))
    a.upsert(doc("pc:a.md", CAKE))
    a.close()
    same = KnowledgeIndex(p, HashEmbedder(256))
    assert same.paths() == ["pc:a.md"]
    same.close()
    b = KnowledgeIndex(p, HashEmbedder(128))
    assert b.paths() == [] and b.stats()["chunks"] == 0
    assert b.upsert(doc("pc:a.md", CAKE))
    assert b.search("cake recipe eggs")
    b.close()


def test_chat_metadata_roundtrip(index):
    chunk = Chunk("[2025-01-01] Bob: lunch at noon?", authors=("Bob",), timestamp="2025-01-01", private=True)
    index.upsert(Document("chat:x", "chat", "x", chunk.text, (chunk,), "f1"))
    (h,) = index.search("lunch noon")
    assert h.authors == ("Bob",) and h.private is True and h.timestamp == "2025-01-01"
    assert h.start_line is None


def test_hash_embedder_properties():
    e = HashEmbedder()
    v = e.embed(["alpha beta", "alpha beta", ""])
    assert v.dtype == np.float32 and v.shape == (3, 256)
    assert np.allclose(v[0], v[1]) and abs(np.linalg.norm(v[0]) - 1) < 1e-5
