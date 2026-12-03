"""Command-line interface: ``jobmatcher fetch | match | eval``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .models import JobPosting, MatchResult, load_jobs, save_jobs
from .text import load_cv


def _cmd_fetch(args: argparse.Namespace) -> int:
    from .sources import PoliteSession, SourceError, fetch_arbeitnow, fetch_greenhouse, fetch_lever

    http = PoliteSession()
    jobs: list[JobPosting] = []
    tasks = [(f"greenhouse:{b}", lambda b=b: fetch_greenhouse(b, http)) for b in args.greenhouse]
    tasks += [(f"lever:{c}", lambda c=c: fetch_lever(c, http)) for c in args.lever]
    if args.arbeitnow:
        tasks.append(("arbeitnow", lambda: fetch_arbeitnow(http, pages=args.arbeitnow)))
    if not tasks:
        print("Nothing to fetch: pass --greenhouse, --lever or --arbeitnow.", file=sys.stderr)
        return 2
    for name, task in tasks:
        try:
            found = task()
            print(f"{name}: {len(found)} postings")
            jobs.extend(found)
        except (SourceError, OSError, ValueError, KeyError) as exc:  # one failing source must not stop the others
            print(f"{name}: skipped ({exc})", file=sys.stderr)
    if args.keywords:
        words = [w.strip().lower() for w in args.keywords.split(",") if w.strip()]
        jobs = [j for j in jobs if any(w in f"{j.title} {j.description}".lower() for w in words)]
    save_jobs(jobs, args.out)
    print(f"Saved {len(jobs)} postings to {args.out}")
    return 0


def _render_markdown(results: list[MatchResult]) -> str:
    lines = ["# Job matches", ""]
    for rank, r in enumerate(results, start=1):
        j = r.job
        lines.append(f"## {rank}. {j.title} - {j.company}")
        meta = [f"retrieval {r.retrieval_score:.2f}"]
        if r.rerank_score is not None:
            meta.append(f"rerank {r.rerank_score:.2f}")
        if r.assessment:
            meta.insert(0, f"**fit {r.assessment.fit_score}/100 ({r.assessment.verdict})**")
        if r.grounding_rate is not None:
            meta.append(f"grounded quotes {r.grounding_rate:.0%}")
        lines.append(" · ".join(meta))
        if j.location or j.url:
            lines.append(f"{j.location} {f'· [posting]({j.url})' if j.url else ''}".strip())
        lines.append("")
        if r.assessment:
            a = r.assessment
            lines += [a.summary, "", f"*Seniority:* {a.seniority_fit}", "", "**Matched**"]
            lines += [f"- {e.requirement} - \"{e.cv_evidence}\"" for e in a.matched_requirements] or ["- none"]
            lines += ["", "**Missing**"]
            lines += [f"- {m}" for m in a.missing_requirements] or ["- none"]
        else:
            lines.append("**Closest requirements**")
            lines += [f"- {p}" for p in r.best_passages]
        lines.append("")
    return "\n".join(lines)


def _cmd_match(args: argparse.Namespace) -> int:
    from .retrieval import (
        CrossEncoderReranker,
        RetrievalConfig,
        SentenceTransformerEmbedder,
        dynamic_cut,
        rerank,
        score_jobs,
    )

    cv_text = load_cv(args.cv)
    jobs = load_jobs(args.jobs)
    config = RetrievalConfig(max_results=args.top_k, min_score=args.min_score)
    print(f"Scoring {len(jobs)} postings with local embeddings...", file=sys.stderr)
    results = dynamic_cut(score_jobs(cv_text, jobs, SentenceTransformerEmbedder(args.embedding_model), config), config)

    if args.rerank:
        print("Re-ranking the shortlist with a cross-encoder...", file=sys.stderr)
        results = rerank(cv_text, results, CrossEncoderReranker())

    if args.explain:
        from .llm import ClaudeExplainer, grounding_rate

        explainer = ClaudeExplainer(cv_text, model=args.model, effort=args.effort, language=args.language)
        for r in results:
            print(f"Assessing with Claude: {r.job.title} ({r.job.company})", file=sys.stderr)
            try:
                r.assessment = explainer.assess(r.job)
                r.grounding_rate = round(grounding_rate(r.assessment, cv_text), 3)
            except Exception as exc:
                print(f"  skipped: {exc}", file=sys.stderr)
        results.sort(key=lambda r: (r.assessment.fit_score if r.assessment else -1, r.retrieval_score), reverse=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_render_markdown(results), encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps([r.model_dump() for r in results], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(results)} matches to {out} and {out.with_suffix('.json')}", file=sys.stderr)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import judge_assessment, keyword_baseline, load_labels, ranking_metrics
    from .retrieval import RetrievalConfig, SentenceTransformerEmbedder, score_jobs

    cv_text = load_cv(args.cv)
    jobs = load_jobs(args.jobs)
    labels = load_labels(args.labels)
    k = args.k

    baseline = keyword_baseline(cv_text, jobs)
    scored = score_jobs(cv_text, jobs, SentenceTransformerEmbedder(args.embedding_model), RetrievalConfig())
    embedding = [r.job.id for r in scored]

    report = {
        "postings": len(jobs),
        "keyword_baseline": ranking_metrics(baseline, labels, k),
        "embedding_retrieval": ranking_metrics(embedding, labels, k),
    }
    print(f"{'method':<22}" + "".join(f"{m:>14}" for m in report["keyword_baseline"]))
    for name in ("keyword_baseline", "embedding_retrieval"):
        print(f"{name:<22}" + "".join(f"{v:>14.3f}" for v in report[name].values()))

    if args.judge:
        from .llm import ClaudeExplainer, grounding_rate

        explainer = ClaudeExplainer(cv_text, model=args.model, effort=args.effort)
        verdicts = []
        for r in scored[: args.judge]:
            assessment = explainer.assess(r.job)
            verdict = judge_assessment(cv_text, r.job, assessment, model=args.model)
            verdicts.append(
                {
                    "job_id": r.job.id,
                    "label": labels.get(r.job.id),
                    "fit_score": assessment.fit_score,
                    "grounding_rate": round(grounding_rate(assessment, cv_text), 3),
                    **verdict.model_dump(),
                }
            )
            print(f"judged {r.job.id}: rating {verdict.rating}/5, faithful={verdict.faithful}")
        n = len(verdicts)
        report["llm_judge"] = {
            "assessments": n,
            "faithful_rate": round(sum(v["faithful"] for v in verdicts) / n, 3),
            "calibrated_rate": round(sum(v["score_calibrated"] for v in verdicts) / n, 3),
            "mean_rating": round(sum(v["rating"] for v in verdicts) / n, 2),
            "mean_grounding_rate": round(sum(v["grounding_rate"] for v in verdicts) / n, 3),
            "details": verdicts,
        }

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved evaluation to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .llm import DEFAULT_EFFORT, DEFAULT_MODEL
    from .retrieval import DEFAULT_EMBEDDING_MODEL

    parser = argparse.ArgumentParser(prog="jobmatcher", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="Collect postings from public job-board APIs")
    f.add_argument("--greenhouse", nargs="*", default=[], metavar="BOARD", help="Greenhouse board tokens")
    f.add_argument("--lever", nargs="*", default=[], metavar="COMPANY", help="Lever company slugs")
    f.add_argument("--arbeitnow", type=int, default=0, metavar="PAGES", help="Pages of the Arbeitnow API")
    f.add_argument("--keywords", help="Comma-separated keywords; keep postings that mention any")
    f.add_argument("--out", default="data/jobs.jsonl")
    f.set_defaults(func=_cmd_fetch)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--cv", required=True, help="CV as PDF, .txt or .md")
        p.add_argument("--jobs", required=True, help="Postings as JSON Lines")
        p.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
        p.add_argument("--model", default=DEFAULT_MODEL, help="Claude model for explanations")
        p.add_argument("--effort", default=DEFAULT_EFFORT, choices=["low", "medium", "high", "xhigh", "max"])

    m = sub.add_parser("match", help="Rank postings for a CV and explain the best ones")
    common(m)
    m.add_argument("--top-k", type=int, default=10, help="Maximum postings in the shortlist")
    m.add_argument("--min-score", type=float, default=0.25, help="Absolute floor for the retrieval score")
    m.add_argument("--rerank", action="store_true", help="Re-rank the shortlist with a cross-encoder")
    m.add_argument("--explain", action="store_true", help="Ask Claude for a grounded fit assessment")
    m.add_argument("--language", default="English", help="Language of the explanations")
    m.add_argument("--out", default="output/matches.md")
    m.set_defaults(func=_cmd_match)

    e = sub.add_parser("eval", help="Measure ranking quality on labelled postings")
    common(e)
    e.add_argument("--labels", required=True, help="CSV with columns job_id,relevance (0-2)")
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--judge", type=int, default=0, metavar="N", help="LLM-as-a-Judge on the top N postings")
    e.add_argument("--out", help="Save the evaluation as JSON")
    e.set_defaults(func=_cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
