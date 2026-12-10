from app import config
from app.ingest.chunker import chunk_document, load_documents

DOCS = config.DOCS_DIR


def read(name):
    return (DOCS / name).read_text(encoding="utf-8")


def test_front_matter_and_section_chunks():
    chunks = chunk_document(read("hr_salary_bands.md"))
    assert [c.section for c in chunks] == ["Band Structure", "Annual Bonus", "Salary Reviews", "Confidentiality"]
    first = chunks[0]
    assert (first.doc_id, first.team, first.version, first.section_id) == ("hr-salary-bands", "hr", "3.1", "band-structure")
    assert first.text.startswith("Salary Bands and Compensation\nBand Structure\n")


def test_handbook_subsections_have_numbered_ids_and_chapter_path():
    chunks = chunk_document(read("employee_handbook.md"), "subsection")
    by_id = {c.section_id: c for c in chunks}
    assert by_id["5.3"].section == "5. Remote and Hybrid Working > 5.3 Working from Another Location"
    assert "20 working days" in by_id["5.3"].text
    assert by_id["5.3"].text.startswith("Employee Handbook 2026\n5. Remote and Hybrid Working > 5.3")
    assert "17.7" in by_id and "19.8" in by_id


def test_section_granularity_gives_whole_chapters():
    sub = chunk_document(read("employee_handbook.md"), "subsection")
    chap = chunk_document(read("employee_handbook.md"), "section")
    assert len(chap) < len(sub)
    assert "5" in {c.section_id for c in chap} and "5.3" not in {c.section_id for c in chap}


def test_latest_version_only():
    chunks = load_documents(DOCS)
    leave = [c for c in chunks if c.doc_id == "hr-leave-policy"]
    assert leave and {c.version for c in leave} == {"2.0"}
    assert not any("20 days of paid annual leave" in c.text for c in chunks)
