"""Embedding-based retrieval: score every posting against the CV.

Both the CV and each posting are split into short passages and embedded with a
multilingual sentence-transformer, so Italian and English text land in the same
vector space. A posting's score combines

* **coverage**: for each posting passage (mostly requirements), the similarity of the
  closest CV passage, averaged over the posting's best-covered passages, and
* **title fit**: similarity between the job title and the whole CV.

Postings are then cut with a dynamic threshold (mean + k * std of the scores of this
batch, never below an absolute floor) and optionally re-ranked with a cross-encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .models import JobPosting, MatchResult
from .text import chunk_text

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised vector per text, shape (n, dim)."""


class SentenceTransformerEmbedder:
    """Local embeddings with sentence-transformers (downloaded once, then cached)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


class CrossEncoderReranker:
    """Second-stage re-ranking of (CV, posting) pairs with a multilingual cross-encoder."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, d) for d in documents])]


@dataclass
class RetrievalConfig:
    top_passages: int = 5
    title_weight: float = 0.25
    threshold_k: float = 0.5
    min_score: float = 0.25
    max_results: int = 10


def score_jobs(
    cv_text: str, jobs: list[JobPosting], embedder: Embedder, config: RetrievalConfig | None = None
) -> list[MatchResult]:
    """Score all postings against the CV and return them sorted, best first."""
    config = config or RetrievalConfig()
    cv_chunks = chunk_text(cv_text)
    if not cv_chunks:
        raise ValueError("The CV is empty or could not be read.")
    cv_vecs = embedder.encode(cv_chunks)
    cv_centroid = cv_vecs.mean(axis=0)
    cv_centroid /= np.linalg.norm(cv_centroid) or 1.0

    results = []
    for job in jobs:
        job_chunks = chunk_text(job.description) or [job.title]
        job_vecs = embedder.encode(job_chunks)
        title_vec = embedder.encode([job.title])[0]

        sims = job_vecs @ cv_vecs.T  # (job passages, cv passages)
        best_per_requirement = sims.max(axis=1)
        k = min(config.top_passages, len(best_per_requirement))
        coverage = float(np.sort(best_per_requirement)[-k:].mean())
        title_fit = float(title_vec @ cv_centroid)
        score = (1 - config.title_weight) * coverage + config.title_weight * title_fit

        order = np.argsort(-best_per_requirement)[:3]
        results.append(
            MatchResult(
                job=job,
                retrieval_score=round(score, 4),
                best_passages=[job_chunks[i] for i in order],
            )
        )
    results.sort(key=lambda r: r.retrieval_score, reverse=True)
    return results


def dynamic_cut(results: list[MatchResult], config: RetrievalConfig | None = None) -> list[MatchResult]:
    """Keep postings that stand out from this batch, never below ``min_score``."""
    config = config or RetrievalConfig()
    if not results:
        return []
    scores = np.array([r.retrieval_score for r in results])
    threshold = max(config.min_score, float(scores.mean() + config.threshold_k * scores.std()))
    kept = [r for r in results if r.retrieval_score >= threshold]
    return (kept or results[:1])[: config.max_results]


def rerank(cv_text: str, results: list[MatchResult], reranker: CrossEncoderReranker) -> list[MatchResult]:
    """Re-order the shortlisted postings with a cross-encoder."""
    if not results:
        return results
    query = cv_text[:2000]
    docs = [f"{r.job.title}\n{r.job.description}"[:2000] for r in results]
    for r, s in zip(results, reranker.score(query, docs)):
        r.rerank_score = round(s, 4)
    return sorted(results, key=lambda r: r.rerank_score, reverse=True)
