"""Manage the index from the command line. Stop the API server first: ChromaDB does not
support two processes using the same folder.

    python -m app.cli ingest data/raw
    python -m app.cli list
    python -m app.cli delete notes.pdf
    python -m app.cli ask "What is this about?"
"""

import argparse
import sys
from pathlib import Path

from app.config import Settings
from app.generation.llm import LLMError
from app.ingestion.loader import SUPPORTED, DocumentError, extension
from app.pipeline import RagPipeline, build_pipeline, load_models


def main(argv: list[str] | None = None, pipeline: RagPipeline | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="index files, or every supported file in a folder")
    ingest.add_argument("paths", nargs="+", type=Path)
    commands.add_parser("list", help="show the indexed documents")
    commands.add_parser("delete", help="remove a document from the index").add_argument("name")
    commands.add_parser("ask", help="ask a question").add_argument("question")
    args = parser.parse_args(argv)

    if pipeline is None:
        settings = Settings.from_env()
        pipeline = build_pipeline(settings, *load_models(settings))

    if args.command == "ingest":
        return _ingest(pipeline, args.paths)
    if args.command == "list":
        for name, chunks in pipeline.store.documents().items():
            print(f"{chunks:6}  {name}")
        return 0
    if args.command == "delete":
        deleted = pipeline.store.delete(args.name)
        print("Deleted." if deleted else "No document with this name.")
        return 0 if deleted else 1

    try:
        answer = pipeline.ask(args.question)
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1
    print(answer.text)
    for source in answer.sources:
        page = f", page {source.page}" if source.page is not None else ""
        print(f"  [{source.number}] {source.source}{page}")
    return 0


def _ingest(pipeline: RagPipeline, paths: list[Path]) -> int:
    failed = False
    for path in paths:
        files = [path]
        if path.is_dir():
            files = sorted(f for f in path.iterdir() if f.is_file() and extension(f.name) in SUPPORTED)
            if not files:
                print(f"No supported files in {path}", file=sys.stderr)
        for file in files:
            try:
                name, chunks = pipeline.ingest(file.name, file.read_bytes())
                print(f"{name}: {chunks} chunks")
            except (DocumentError, OSError) as e:
                print(f"{file.name}: {e}", file=sys.stderr)
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    # File names and answers can hold characters the Windows console encoding lacks.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
