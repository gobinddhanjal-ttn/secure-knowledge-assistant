"""Front matter parsing and markdown chunking."""
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+")


@dataclass
class Chunk:
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    section: str
    section_id: str
    text: str  # title + section path + body, ready to embed

    @property
    def uid(self) -> str:
        return f"{self.doc_id}@{self.version}#{self.section_id}"

    def metadata(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "team": self.team,
            "date": self.date,
            "version": self.version,
            "section": self.section,
            "section_id": self.section_id,
        }


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse_front_matter(raw: str) -> tuple[dict, str]:
    match = FRONT_MATTER.match(raw)
    if not match:
        raise ValueError("document has no front matter")
    meta = yaml.safe_load(match.group(1)) or {}
    for field in ("title", "doc_id", "team", "date", "version"):
        if field not in meta:
            raise ValueError(f"front matter missing '{field}'")
    meta = {k: str(v) for k, v in meta.items()}
    return meta, raw[match.end():]


def _section_id(heading: str) -> str:
    numbered = NUMBERED.match(heading)
    return numbered.group(1) if numbered else slugify(heading)


def _split_headings(body: str, prefix: str) -> list[tuple[str, str]]:
    """Split body on headings that start with `prefix` (e.g. '## '). Text before the first one is dropped."""
    parts: list[tuple[str, str]] = []
    heading, lines = None, []
    for line in body.splitlines():
        if line.startswith(prefix):
            if heading is not None:
                parts.append((heading, "\n".join(lines).strip()))
            heading, lines = line[len(prefix):].strip(), []
        elif heading is not None:
            lines.append(line)
    if heading is not None:
        parts.append((heading, "\n".join(lines).strip()))
    return parts


def chunk_document(raw: str, granularity: str = "subsection") -> list[Chunk]:
    if granularity not in ("section", "subsection"):
        raise ValueError("granularity must be 'section' or 'subsection'")
    meta, body = parse_front_matter(raw)
    chunks: list[Chunk] = []

    def add(section: str, section_id: str, content: str) -> None:
        if not content.strip():
            return
        text = f"{meta['title']}\n{section}\n\n{content.strip()}"
        chunks.append(Chunk(meta["doc_id"], meta["title"], meta["team"], meta["date"],
                            meta["version"], section, section_id, text))

    for chapter, chapter_body in _split_headings(body, "## "):
        intro, _, rest = ("\n" + chapter_body).partition("\n### ")
        subsections = _split_headings("### " + rest, "### ") if rest else []
        if granularity == "section" or not subsections:
            add(chapter, _section_id(chapter), chapter_body)
            continue
        add(chapter, _section_id(chapter), intro)
        for sub_heading, sub_body in subsections:
            add(f"{chapter} > {sub_heading}", _section_id(sub_heading), sub_body)
    return chunks


def load_documents(docs_dir: Path, granularity: str = "subsection") -> list[Chunk]:
    """Chunk every doc, keeping only the latest version of each doc_id."""
    latest: dict[str, tuple[tuple, list[Chunk]]] = {}
    for path in sorted(docs_dir.glob("*.md")):
        chunks = chunk_document(path.read_text(encoding="utf-8"), granularity)
        if not chunks:
            continue
        key = (_version_key(chunks[0].version), chunks[0].date)
        doc_id = chunks[0].doc_id
        if doc_id not in latest or key > latest[doc_id][0]:
            latest[doc_id] = (key, chunks)
    return [c for _, chunks in latest.values() for c in chunks]


def _version_key(version: str) -> tuple:
    return tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[.\-]", version))
