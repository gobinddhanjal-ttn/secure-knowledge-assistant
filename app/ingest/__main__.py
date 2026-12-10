"""CLI: python -m app.ingest [--granularity section|subsection]"""
import argparse
from pathlib import Path

from app import config
from app.ingest import ingest


def main() -> None:
    parser = argparse.ArgumentParser(description="Index sample documents into Chroma.")
    parser.add_argument("--docs-dir", default=str(config.DOCS_DIR))
    parser.add_argument("--chroma-dir", default=str(config.CHROMA_DIR))
    parser.add_argument("--granularity", choices=["section", "subsection"], default=config.CHUNK_GRANULARITY)
    args = parser.parse_args()
    count = ingest(docs_dir=Path(args.docs_dir), granularity=args.granularity, chroma_dir=Path(args.chroma_dir))
    print(f"Indexed {count} chunks ({args.granularity}) into {args.chroma_dir}")


if __name__ == "__main__":
    main()

