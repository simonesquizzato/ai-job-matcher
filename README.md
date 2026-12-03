# AI Job Matcher

Rank job postings against a CV with local multilingual embeddings, then ask Claude for a structured, evidence-grounded assessment of the best matches: which requirements the CV covers (with a quote from the CV as proof), what is missing, and an overall fit score.

The project is a small end-to-end retrieval-augmented generation (RAG) pipeline with evaluation built in: ranking metrics against labelled data, a keyword baseline to beat, an automatic grounding check on every LLM explanation and an optional LLM-as-a-Judge pass.

```mermaid
flowchart LR
    A[Job-board APIs<br/>Greenhouse · Lever · Arbeitnow] --> B[Normalise<br/>HTML → text, de-dup]
    C[CV<br/>PDF / Markdown] --> D[Chunk into passages]
    B --> D
    D --> E[Multilingual embeddings<br/>sentence-transformers]
    E --> F[Score: requirement coverage<br/>+ title fit]
    F --> G[Dynamic threshold<br/>mean + k·std]
    G --> H[Optional cross-encoder<br/>re-ranking]
    H --> I[Claude: structured fit<br/>assessment per posting]
    I --> J[Grounding check<br/>quotes must be in the CV]
    J --> K[Report<br/>Markdown + JSON]
```

## How it works

1. **Collect.** `jobmatcher fetch` pulls postings only from public, documented JSON APIs (Greenhouse Job Board API, Lever Postings API, Arbeitnow). The client identifies itself, waits 2 seconds between calls to the same host, backs off on HTTP 429 and stops on 401/403. Sites whose terms forbid automated access are deliberately not supported.
2. **Retrieve.** The CV and each posting are split into short passages (one bullet ≈ one requirement) and embedded with `paraphrase-multilingual-MiniLM-L12-v2`, so Italian and English postings share one vector space. A posting's score is 75% *requirement coverage* (for each posting passage, the similarity of the closest CV passage, averaged over the best-covered ones) and 25% *title fit* (job title against the whole CV).
3. **Shortlist.** A dynamic threshold keeps postings that stand out from the current batch (mean + 0.5·std, never below an absolute floor), and a multilingual cross-encoder can re-rank the shortlist (`--rerank`).
4. **Explain.** For each shortlisted posting, Claude (`claude-opus-5-5`) returns a `MatchAssessment` through structured outputs: fit score, verdict, matched requirements with a verbatim CV quote, missing requirements, seniority fit and a short summary. The CV and the instructions sit in a cached system prompt; the posting is wrapped in tags and treated as untrusted data, so instructions hidden in a posting are ignored.
5. **Check.** Every quote is verified against the CV (`grounding_rate`), which turns "is the explanation made up?" into a number.

## Quickstart

```bash
git clone https://github.com/simonesquizzato/ai-job-matcher.git
cd ai-job-matcher
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Rank the sample postings for the sample (fictional) CV, no API key needed
jobmatcher match --cv data/sample/cv_sample.md --jobs data/sample/jobs_sample.jsonl --top-k 6

# Add Claude explanations (needs ANTHROPIC_API_KEY or an `ant auth login` profile)
export ANTHROPIC_API_KEY=...
jobmatcher match --cv data/sample/cv_sample.md --jobs data/sample/jobs_sample.jsonl \
    --top-k 5 --rerank --explain --out output/matches.md

# Collect real postings, then match your own CV
jobmatcher fetch --arbeitnow 2 --greenhouse <board-token> --lever <company-slug> \
    --keywords "data,analyst,machine learning" --out data/jobs.jsonl
jobmatcher match --cv path/to/your_cv.pdf --jobs data/jobs.jsonl --explain --language Italian
```

The first run downloads the embedding model from Hugging Face (and the cross-encoder, with `--rerank`); after that, everything up to the LLM step runs offline.

## Evaluation

```bash
jobmatcher eval --cv data/sample/cv_sample.md --jobs data/sample/jobs_sample.jsonl \
    --labels data/sample/labels.csv --k 5 --out output/eval.json
# add --judge 5 to run LLM-as-a-Judge on the top 5 assessments (uses the API)
```

On the bundled sample (18 synthetic postings, relevance labelled 0–2 by hand for the sample CV):

| Method | Precision@5 | nDCG@5 | MRR |
| --- | --- | --- | --- |
| Keyword overlap (baseline) | 1.000 | 0.913 | 1.000 |
| Embedding retrieval | 1.000 | 1.000 | 1.000 |

Both methods find relevant postings; embeddings order them better. The sample is deliberately small and easy, so treat it as a regression test rather than a benchmark: the next step is a larger labelled set built from real postings.

The `--judge` option grades each Claude assessment with a second Claude call against a rubric (faithful to the CV and posting, gaps complete, score calibrated, 1–5 rating) and reports the rates together with the deterministic grounding rate.

## Project layout

```
src/jobmatcher/
  sources.py    job-board API clients with polite rate limiting
  text.py       CV loading (PDF/Markdown), HTML cleaning, chunking
  retrieval.py  embeddings, coverage scoring, dynamic threshold, re-ranking
  llm.py        Claude structured assessment and grounding check
  evaluate.py   precision@k, nDCG@k, MRR, keyword baseline, LLM-as-a-Judge
  cli.py        `jobmatcher fetch | match | eval`
data/sample/    fictional CV, synthetic postings, relevance labels
tests/          offline tests (fake embedder, mocked Claude client)
```

Run the tests with `pytest`: they need no model download and no API key.

## Configuration

| Setting | How | Default |
| --- | --- | --- |
| Claude model | `--model` or `JOBMATCHER_MODEL` | `claude-opus-5-5` |
| Reasoning effort | `--effort` or `JOBMATCHER_EFFORT` | `medium` |
| Embedding model | `--embedding-model` | `paraphrase-multilingual-MiniLM-L12-v2` |
| Explanation language | `--language` | English |

Requests opt into server-side refusal fallbacks (`fallbacks: "default"`), so a declined request is retried on a fallback model instead of failing.

## Privacy

Your CV never leaves your machine during retrieval. With `--explain`, the CV and the shortlisted postings are sent to the Anthropic API. Keep personal files out of the repository: `data/private/` and `output/` are git-ignored.

## Roadmap

- MCP server exposing `search_jobs` and `assess_fit` as tools for coding agents
- Agentic mode: Claude chooses sources and queries, then drafts tailored CV bullet points
- Streamlit dashboard for browsing matches
- Larger labelled evaluation set from real postings

## License

MIT
