import pytest
from pypdf import PdfWriter

from ragprobe.documents import DocumentStore, read_pages
from ragprobe.errors import ConfigError, JudgeError
from ragprobe.generate import generate_testset
from ragprobe.models import ReviewStatus

PAGE = "The library is open every day from nine in the morning until eight in the evening. " * 2


def drafts(schema, request):
    return {"questions": [{"question": "متى تفتح المكتبة؟", "answer": "التاسعة"}] * 5}


def test_drafts_need_review_and_point_at_their_page(tmp_path, make_judge):
    (tmp_path / "My Guide.txt").write_text(f"short\f{PAGE}", encoding="utf-8")
    items = generate_testset(tmp_path, make_judge(drafts), per_page=2)
    assert len(items) == 2
    assert {item.status for item in items} == {ReviewStatus.NEEDS_REVIEW}
    assert items[0].reference_sources[0].model_dump() == {"source": "My Guide.txt", "page": 2}
    assert (items[0].id, items[0].language) == ("my-guide-p2-001", "ar")


def test_pages_are_spread_over_the_documents(tmp_path, make_judge):
    (tmp_path / "a.txt").write_text("\f".join([PAGE] * 10))
    judge = make_judge(drafts)
    items = generate_testset(tmp_path, judge, per_page=1, max_pages=2)
    assert [item.reference_sources[0].page for item in items] == [1, 6]


def test_failed_pages_are_skipped_with_a_warning(tmp_path, make_judge):
    (tmp_path / "a.txt").write_text(PAGE)
    (tmp_path / "b.txt").write_text(PAGE)
    warnings = []

    def reply(schema, request):
        return JudgeError("no") if request["document"] == "a.txt" else drafts(schema, request)

    assert generate_testset(tmp_path, make_judge(reply), warn=warnings.append)
    assert "a.txt" in warnings[0]


def test_no_drafts_at_all_is_an_error(tmp_path, make_judge):
    (tmp_path / "a.txt").write_text(PAGE)
    with pytest.raises(JudgeError, match="no questions"):
        generate_testset(tmp_path, make_judge({"questions": []}))


def test_documents_without_text_are_explained(tmp_path, make_judge):
    with pytest.raises(ConfigError, match=r"No \.pdf"):
        generate_testset(tmp_path, make_judge(drafts))
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(tmp_path / "scan.pdf")
    with pytest.raises(ConfigError, match="OCR"):
        generate_testset(tmp_path, make_judge(drafts))


def test_store_finds_pages_by_file_name(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "Guide.txt").write_text("one\ftwo")
    store = DocumentStore(tmp_path)
    assert store.text("docs/guide.TXT", 2).strip() == "two"
    assert "one" in store.text("guide.txt", None)
    assert store.text("guide.txt", 3) is None
    assert store.text("nope.txt", 1) is None


def test_broken_pdf_is_reported(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    with pytest.raises(ConfigError, match=r"bad\.pdf"):
        list(read_pages(tmp_path))
