from parkwise.knowledge.chunking import chunk_markdown, load_documents
from tests.conftest import ROOT


def test_one_chunk_per_section_with_stable_ids():
    docs = chunk_markdown("# Title\n\n## First {#one}\nAlpha.\n\n## Second section\nBeta.\n", "doc")
    assert [d.metadata["chunk_id"] for d in docs] == ["doc#one", "doc#second_section"]
    assert docs[0].page_content.startswith("Title - First")


def test_all_documents_load_and_cover_eval_labels(qa):
    docs = load_documents(ROOT / "data" / "static")
    ids = {d.metadata["chunk_id"] for d in docs}
    assert len({d.metadata["doc_id"] for d in docs}) == 13 and len(ids) == len(docs)
    labels = {s for it in qa for s in it.get("relevant_sections", [])}
    assert labels <= ids


def test_ingestion_masks_pii_before_embedding(kb):
    contact = kb.search("duty manager phone email contact", k=1)[0]
    assert contact.metadata["chunk_id"] == "safety_security#contact"
    assert "+90 532" not in contact.page_content and "Ahmet" not in contact.page_content
    assert "<PHONE_NUMBER>" in contact.page_content


def test_search_returns_k_scored_results(kb):
    docs = kb.search("What is the height limit on the upper floors?", k=3)
    assert len(docs) == 3 and docs[0].metadata["chunk_id"] == "floors_layout#height_limits"
    assert all("score" in d.metadata for d in docs)
    assert kb.count() == 72
