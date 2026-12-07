"""Split the static Markdown documents into one chunk per '## Section {#id}'.

Chunk ids are '<doc_id>#<section_id>' and match the labels in eval/qa_dataset.json."""
from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document

_SECTION = re.compile(r"^##\s+(?P<heading>.+?)\s*(?:\{#(?P<sid>[\w-]+)\})?\s*$", re.M)
_TITLE = re.compile(r"^#\s+(.+?)\s*$", re.M)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def chunk_markdown(text: str, doc_id: str, source: str = "") -> list[Document]:
    title_m = _TITLE.search(text)
    title = title_m.group(1) if title_m else doc_id
    matches = list(_SECTION.finditer(text))
    docs = []
    for i, m in enumerate(matches):
        body = text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)].strip()
        if not body:
            continue
        heading = m.group("heading").strip()
        section_id = m.group("sid") or _slug(heading)
        docs.append(Document(
            page_content=f"{title} - {heading}\n{body}",
            metadata={"chunk_id": f"{doc_id}#{section_id}", "doc_id": doc_id, "section_id": section_id,
                      "title": title, "heading": heading, "source": source},
        ))
    return docs


def load_documents(docs_dir: Path | str) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        docs.extend(chunk_markdown(path.read_text(encoding="utf-8"), path.stem, source=path.name))
    return docs
