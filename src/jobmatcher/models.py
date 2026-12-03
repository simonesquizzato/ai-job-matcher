"""Data models shared across the pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    """A job posting normalised from any source."""

    id: str
    title: str
    company: str
    description: str
    location: str = ""
    url: str = ""
    source: str = "local"
    published: str | None = None


class Evidence(BaseModel):
    """A requirement of the posting and the CV passage that covers it."""

    requirement: str = Field(description="Requirement taken from the job posting")
    cv_evidence: str = Field(description="Short verbatim quote from the CV that covers the requirement")


class MatchAssessment(BaseModel):
    """Structured output returned by the LLM for one CV/posting pair."""

    fit_score: int = Field(description="Overall fit from 0 (no fit) to 100 (perfect fit)")
    verdict: Literal["strong", "medium", "weak"]
    matched_requirements: list[Evidence]
    missing_requirements: list[str] = Field(description="Requirements the CV does not show")
    seniority_fit: str = Field(description="One sentence on required vs. available experience")
    summary: str = Field(description="Two or three sentences explaining the score")


class MatchResult(BaseModel):
    """Final result for one posting: retrieval score plus optional LLM assessment."""

    job: JobPosting
    retrieval_score: float
    best_passages: list[str] = []
    rerank_score: float | None = None
    assessment: MatchAssessment | None = None
    grounding_rate: float | None = None


def load_jobs(path: str | Path) -> list[JobPosting]:
    """Load postings from a JSON Lines file (one posting per line)."""
    jobs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                jobs.append(JobPosting.model_validate_json(line))
    return jobs


def save_jobs(jobs: list[JobPosting], path: str | Path) -> None:
    """Write postings to a JSON Lines file, de-duplicated by id."""
    seen: set[str] = set()
    with open(path, "w", encoding="utf-8") as f:
        for job in jobs:
            if job.id in seen:
                continue
            seen.add(job.id)
            f.write(json.dumps(job.model_dump(), ensure_ascii=False) + "\n")
