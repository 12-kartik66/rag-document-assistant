"""Measure retrieval quality, and optionally answer quality with RAGAS.

    python -m eval.evaluate            how often the right passage is retrieved (local, free)
    python -m eval.evaluate --ragas    also grade the answers with an LLM (uses the Groq API)

By default it tests the sample document. To test your own files, pass --documents and a
--questions file in the format of eval/test_questions.json. `expected` is a phrase that
the right passage contains.
"""

import argparse
import json
import sys
import uuid
from pathlib import Path

from app.config import Settings
from app.generation.llm import GroqLLM
from app.pipeline import RagPipeline, load_models
from app.retrieval.store import DocumentStore, chroma_client

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parent / "deploy" / "sample_document.md"


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline")
    parser.add_argument("--documents", nargs="+", type=Path, default=[SAMPLE])
    parser.add_argument("--questions", type=Path, default=HERE / "test_questions.json")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument("--limit", type=int, help="use only the first questions")
    parser.add_argument("--k", type=int, default=3, help="passages per question (default 3)")
    parser.add_argument("--ragas", action="store_true", help="also grade the answers")
    args = parser.parse_args()

    settings = Settings.from_env()
    embedder, reranker = load_models(settings)
    # An in-memory index, so evaluation never touches the real one.
    store = DocumentStore(chroma_client(None), embedder, f"eval-{uuid.uuid4().hex}")
    pipeline = RagPipeline(settings, store, reranker, GroqLLM(settings))
    for path in args.documents:
        pipeline.ingest(path.name, path.read_bytes())

    questions = json.loads(args.questions.read_text(encoding="utf-8"))[: args.limit]
    results = retrieval_results(pipeline, questions, args.k)
    scores = {
        "hit_rate": _mean([r["rank"] is not None for r in results]),
        "mean_reciprocal_rank": _mean([1 / r["rank"] if r["rank"] else 0 for r in results]),
    }
    if args.ragas:
        scores.update(ragas_scores(pipeline, settings, questions, results, args.k))

    args.output.write_text(
        json.dumps({"k": args.k, "scores": scores, "questions": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for result in results:
        rank = f"rank {result['rank']}" if result["rank"] else "MISSED"
        print(f"{rank:7} {result['question']}")
    print(json.dumps(scores, indent=2))
    print(f"Details: {args.output}")


def retrieval_results(pipeline: RagPipeline, questions: list[dict], k: int) -> list[dict]:
    """Find the position of the first passage that contains the expected phrase."""
    results = []
    for item in questions:
        chunks = pipeline.retrieve(item["question"], k)
        # Ignore line breaks: PDF text wraps in the middle of phrases.
        phrase = " ".join(item["expected"].lower().split())
        ranks = (n for n, c in enumerate(chunks, 1) if phrase in " ".join(c.content.lower().split()))
        results.append({"question": item["question"], "rank": next(ranks, None)})
    return results


def ragas_scores(pipeline, settings, questions, results, k) -> dict:
    try:
        from datasets import Dataset
        from langchain_groq import ChatGroq
        from langchain_huggingface import HuggingFaceEmbeddings
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy
        from ragas.run_config import RunConfig
    except ImportError as e:
        sys.exit(f"Missing dependency: {e}. Run: pip install -r eval/requirements.txt")

    rows = []
    for item, result in zip(questions, results):
        result["answer"] = pipeline.ask(item["question"], k).text
        rows.append(
            {
                "user_input": item["question"],
                "response": result["answer"],
                "retrieved_contexts": [c.content for c in pipeline.retrieve(item["question"], k)],
                "reference": item["ground_truth"],
            }
        )

    judge = ChatGroq(model=settings.eval_model, api_key=settings.groq_api_key)
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextRecall()]
    frame = evaluate(
        Dataset.from_list(rows),
        metrics=metrics,
        llm=LangchainLLMWrapper(judge, bypass_n=True, bypass_temperature=True),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        # One request at a time, with long waits, to stay inside Groq's free limits.
        run_config=RunConfig(max_workers=1, timeout=180, max_retries=10, max_wait=30),
    ).to_pandas()

    scores = {}
    for metric in metrics:
        values = frame[metric.name].dropna()
        scores[metric.name] = _mean(list(values))
        if len(values) < len(frame):
            print(f"{metric.name}: {len(frame) - len(values)} questions could not be graded")
        for result, value in zip(results, frame[metric.name]):
            result[metric.name] = None if value != value else round(float(value), 4)
    return scores


def _mean(values: list) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


if __name__ == "__main__":
    main()
