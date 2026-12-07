"""CLI: rebuild the vector index from data/static/*.md.

    python -m parkwise.knowledge.ingest
"""
from __future__ import annotations

import argparse
import logging

from parkwise.config import get_settings
from parkwise.guardrails.pii import get_pii_detector
from parkwise.knowledge.store import KnowledgeBase
from parkwise.llm.embeddings import get_embeddings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", default=None)
    args = parser.parse_args()
    logging.basicConfig(level="INFO", format="%(levelname)s %(message)s")
    settings = get_settings()
    kb = KnowledgeBase(settings, get_embeddings(settings), get_pii_detector())
    try:
        stats = kb.ingest(args.docs_dir)
        print(f"Indexed {stats.chunks} chunks into '{stats.collection}' ({stats.backend}). "
              f"Masked PII entities: {stats.masked_entities or 'none'}")
    finally:
        kb.close()


if __name__ == "__main__":
    main()
