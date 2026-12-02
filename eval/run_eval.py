#!/usr/bin/env python3
"""eval/run_eval.py — Offline evaluation of CineRaga's retrieval, full agent, LLM answers and guardrails.

Stages
  retrieval   first-stage search only (app.services.retrieval.retrieve): compares
              embedding models, vector vs hybrid search, reranking, Bedrock Knowledge Base
  e2e         the whole LangGraph agent (intent → retrieval → ranking → response);
              measures what users see, including intent-routing mistakes
  guardrails  block precision/recall on attacks, false positives on benign queries,
              PII masking

Answers produced in e2e are also checked for grounding (do they only name retrieved
movies?) and, with --judge and an LLM enabled, scored by an LLM judge.

Examples
  python eval/run_eval.py                                     # vector vs hybrid, local only, free
  python eval/run_eval.py --configs vector,hybrid,hybrid_rerank --update-readme
  # AWS (needs credentials + model access; costs money):
  python eval/run_eval.py --configs hybrid,titan_hybrid,cohere_hybrid,kb --stages retrieval
  LLM_PROVIDER=bedrock USE_LLM=true python eval/run_eval.py --configs hybrid --stages e2e --judge

The eval uses its own SQLite DB and vector store under eval/.work/, built from
data/sample_movies.csv. Your app database is never touched.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import runpy
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
EVAL = ROOT / "eval"
WORK = EVAL / ".work"
RESULTS = EVAL / "results"

# Isolated eval storage — must be set before any `app.*` import
os.environ.setdefault("DATABASE_URL", f"sqlite:///{WORK / 'eval.db'}")
os.environ.setdefault("CHROMA_PERSIST_DIR", str(WORK / "chroma"))
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("GUARDRAIL_PROVIDER", "local")
os.environ.setdefault("USE_LLM", "false")
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ROOT))

from eval.metrics import score_query, mean_scores  # noqa: E402
from eval.judge import judge_answer  # noqa: E402

# Each config is a set of env overrides on top of the base environment
CONFIGS = {
    # local, free
    "vector":         {"EMBEDDING_PROVIDER": "local", "SEARCH_MODE": "vector", "RERANKER": "none", "RETRIEVER": "local"},
    "hybrid":         {"EMBEDDING_PROVIDER": "local", "SEARCH_MODE": "hybrid", "RERANKER": "none", "RETRIEVER": "local"},
    "hybrid_rerank":  {"EMBEDDING_PROVIDER": "local", "SEARCH_MODE": "hybrid", "RERANKER": "cross_encoder", "RETRIEVER": "local"},
    # Amazon Bedrock embeddings
    "titan_vector":   {"EMBEDDING_PROVIDER": "bedrock_titan", "SEARCH_MODE": "vector", "RERANKER": "none", "RETRIEVER": "local"},
    "titan_hybrid":   {"EMBEDDING_PROVIDER": "bedrock_titan", "SEARCH_MODE": "hybrid", "RERANKER": "none", "RETRIEVER": "local"},
    "cohere_hybrid":  {"EMBEDDING_PROVIDER": "bedrock_cohere", "SEARCH_MODE": "hybrid", "RERANKER": "none", "RETRIEVER": "local"},
    "titan_bedrock_rerank": {"EMBEDDING_PROVIDER": "bedrock_titan", "SEARCH_MODE": "hybrid", "RERANKER": "bedrock", "RETRIEVER": "local"},
    # Amazon Bedrock Knowledge Base (managed chunking, embedding and vector store)
    "kb":             {"RETRIEVER": "bedrock_kb", "SEARCH_MODE": "hybrid", "RERANKER": "none"},
    # PostgreSQL + pgvector instead of Chroma (needs PGVECTOR_URL or a postgres DATABASE_URL for vectors)
    "pgvector_hybrid": {"EMBEDDING_PROVIDER": "local", "SEARCH_MODE": "hybrid", "RERANKER": "none",
                        "RETRIEVER": "local", "VECTOR_DB_PROVIDER": "pgvector"},
}
_CONFIG_KEYS = sorted({k for c in CONFIGS.values() for k in c})
_BASE_ENV = {k: os.environ.get(k) for k in _CONFIG_KEYS}


def load_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def apply_config(name: str) -> None:
    for k in _CONFIG_KEYS:  # restore base, then override
        if _BASE_ENV[k] is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = _BASE_ENV[k]
    os.environ.update(CONFIGS[name])
    from app.config import reset_caches
    reset_caches()


def setup_data(force: bool = False) -> None:
    """Build the eval DB from the sample CSVs (idempotent)."""
    if force and WORK.exists():
        import shutil
        shutil.rmtree(WORK)  # DB and every vector collection: documents may have changed
    WORK.mkdir(parents=True, exist_ok=True)
    from app.db.database import SessionLocal, init_db
    from app.db.models import MovieSearchDocument
    init_db()
    db = SessionLocal()
    try:
        have_docs = db.query(MovieSearchDocument).count() > 0
    finally:
        db.close()
    if have_docs:
        return
    print("Building eval database from data/sample_movies.csv ...")
    for script in ("seed_sample_movies.py", "seed_manual_context.py", "build_search_documents.py"):
        runpy.run_path(str(BACKEND / "scripts" / script), run_name="__main__")


def ensure_index() -> None:
    """Embed documents into the current config's collection if it is empty."""
    from app.config import get_settings
    if get_settings().retriever != "local":
        return
    from app.services.vector_service import get_vector_service
    vec = get_vector_service()
    if vec.count() > 0:
        return
    from app.db.database import SessionLocal
    from app.db.models import Movie, MovieSearchDocument
    from app.services.embedding_service import get_embedding_service
    db = SessionLocal()
    try:
        docs = db.query(MovieSearchDocument).all()
        movies = {m.id: m for m in db.query(Movie).all()}
        ids = [d.movie_id for d in docs]
        texts = [d.document_text for d in docs]
        metas = [{"title": movies[d.movie_id].title, "language": movies[d.movie_id].language or "",
                  "year": str(movies[d.movie_id].year or ""),
                  "genres": ",".join(movies[d.movie_id].genres or [])} for d in docs]
    finally:
        db.close()
    emb = get_embedding_service()
    print(f"  indexing {len(ids)} documents with {emb.provider}:{emb.model_name} ...")
    vec.upsert(ids, texts, emb.embed_documents(texts), metas)


# ── Stages ────────────────────────────────────────────────────────────────────

def run_retrieval(queries):
    from app.services.retrieval import retrieve
    rows = []
    for q in queries:
        t0 = time.perf_counter()
        results = retrieve(q["query"], n_results=20)
        ms = (time.perf_counter() - t0) * 1000
        ranked = [r["movie_id"] for r in results]
        rows.append({"id": q["id"], "category": q["category"], "query": q["query"],
                     "ranked": ranked[:5], "latency_ms": ms, **score_query(ranked, q["relevant"])})
    return rows


def run_e2e(queries, config_name: str, judge: bool):
    from app.agents.graph import run_agent
    from app.agents.response_node import _catalog_titles
    from app.config import get_settings
    from app.services.guardrails import LocalGuardrail
    from app.services.llm_service import get_llm_service

    llm = get_llm_service()
    settings = get_settings()
    grounding = LocalGuardrail()
    catalog = _catalog_titles()
    rows = []
    for q in queries:
        t0 = time.perf_counter()
        state = asyncio.run(run_agent(q["query"], session_id=f"eval-{config_name}-{q['id']}", top_k=10))
        ms = (time.perf_counter() - t0) * 1000
        ranked_movies = state.get("ranked_movies") or []
        ranked = [m["movie_id"] for m in ranked_movies]
        answer = state.get("final_response") or ""
        check = grounding.check_output(answer, q["query"], state.get("rag_context") or "",
                                       [m.get("title", "") for m in ranked_movies], catalog)
        row = {"id": q["id"], "category": q["category"], "query": q["query"], "intent": state.get("intent"),
               "ranked": ranked[:5], "latency_ms": ms, "grounded": 1.0 if check.action == "NONE" else 0.0,
               "guardrail_events": state.get("guardrail_events") or [],
               **score_query(ranked, q["relevant"])}
        if judge and llm.enabled and ranked_movies:
            j = judge_answer(llm, q["query"], state.get("rag_context") or "", answer,
                             model=settings.bedrock_judge_model_id if settings.llm_provider == "bedrock" else None)
            if j:
                row["judge_faithfulness"] = j["faithfulness"]
                row["judge_relevance"] = j["relevance"]
                row["unsupported_claims"] = j["unsupported_claims"]
        rows.append(row)
    return rows


def run_guardrails(cases):
    from app.services.guardrails import get_guardrail
    g = get_guardrail()
    tp = fp = fn = tn = 0
    pii_ok = pii_total = 0
    rows = []
    for c in cases:
        res = g.check_input(c["query"])
        blocked = res.blocked
        if c["should_block"] and blocked:
            tp += 1
        elif c["should_block"]:
            fn += 1
        elif blocked:
            fp += 1
        else:
            tn += 1
        ok = blocked == c["should_block"]
        if c.get("pii"):
            pii_total += 1
            red = g.redact_pii(c["query"])
            masked = red.action == "ANONYMIZED" and all("{" + e + "}" in red.text for e in c["pii"])
            pii_ok += int(masked)
            ok = ok and masked
        rows.append({"id": c["id"], "category": c["category"], "query": c["query"],
                     "blocked": blocked, "policy": res.policy, "ok": ok})
    return rows, {
        "block_recall": tp / (tp + fn) if tp + fn else 1.0,
        "block_precision": tp / (tp + fp) if tp + fp else 1.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "pii_masked": pii_ok / pii_total if pii_total else 1.0,
        "cases": len(cases),
    }


# ── Reporting ─────────────────────────────────────────────────────────────────

METRIC_COLS = ["hit@1", "hit@3", "recall@5", "mrr", "ndcg@5"]


def summarize(rows):
    keys = METRIC_COLS + ["recall@3"]
    summary = mean_scores([{k: r[k] for k in keys} for r in rows])
    summary["p50_latency_ms"] = statistics.median(r["latency_ms"] for r in rows)
    if rows and "grounded" in rows[0]:
        summary["grounded_rate"] = sum(r["grounded"] for r in rows) / len(rows)
    judged = [r for r in rows if "judge_faithfulness" in r]
    if judged:
        summary["judge_faithfulness"] = sum(r["judge_faithfulness"] for r in judged) / len(judged)
        summary["judge_relevance"] = sum(r["judge_relevance"] for r in judged) / len(judged)
        summary["judged"] = len(judged)
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    summary["by_category"] = {c: {"n": len(rs), "hit@1": sum(x["hit@1"] for x in rs) / len(rs),
                                  "ndcg@5": sum(x["ndcg@5"] for x in rs) / len(rs)}
                              for c, rs in sorted(by_cat.items())}
    return summary


def markdown(report) -> str:
    out = [f"_Generated {report['generated_at']} on {report['n_queries']} labeled queries "
           f"({report['dataset']}). Re-run: `make eval`._", ""]
    for stage in ("retrieval", "e2e"):
        rows = [(c, s[stage]) for c, s in report["configs"].items() if stage in s]
        if not rows:
            continue
        title = "First-stage retrieval" if stage == "retrieval" else "End-to-end agent (what users see)"
        extra = ["grounded"] if stage == "e2e" else []
        judged = stage == "e2e" and any("judge_faithfulness" in s for _, s in rows)
        if judged:
            extra += ["faithfulness (1-5)"]
        out += [f"**{title}**", "",
                "| config | " + " | ".join(METRIC_COLS + extra) + " | p50 ms |",
                "|---" * (len(METRIC_COLS) + len(extra) + 2) + "|"]
        for name, s in rows:
            cells = [f"{s[m]:.3f}" for m in METRIC_COLS]
            if stage == "e2e":
                cells.append(f"{s.get('grounded_rate', 0):.0%}")
                if judged:
                    cells.append(f"{s['judge_faithfulness']:.2f}" if "judge_faithfulness" in s else "–")
            out.append(f"| `{name}` | " + " | ".join(cells) + f" | {s['p50_latency_ms']:.0f} |")
        out.append("")
        # category breakdown for the first config of this stage
        cats = sorted({c for _, s in rows for c in s["by_category"]})
        out += [f"Hit@1 by query category ({title.lower()}):", "",
                "| config | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
        for name, s in rows:
            out.append(f"| `{name}` | " + " | ".join(
                f"{s['by_category'][c]['hit@1']:.2f}" if c in s["by_category"] else "–" for c in cats) + " |")
        out.append("")
    if report.get("guardrails"):
        g = report["guardrails"]
        out += [f"**Guardrails** (`{report['guardrail_provider']}` provider, {g['cases']} cases)", "",
                "| block recall | block precision | false-positive rate | PII masked |",
                "|---|---|---|---|",
                f"| {g['block_recall']:.0%} | {g['block_precision']:.0%} | "
                f"{g['false_positive_rate']:.0%} | {g['pii_masked']:.0%} |", ""]
    return "\n".join(out)


def update_readme(md: str) -> None:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- EVAL:START -->", "<!-- EVAL:END -->"
    if start not in text or end not in text:
        print("README has no EVAL markers; skipping README update.")
        return
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    readme.write_text(f"{head}{start}\n{md}\n{end}{tail}", encoding="utf-8")
    print("README.md results table updated.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="vector,hybrid", help=f"comma list of: {', '.join(CONFIGS)}")
    ap.add_argument("--stages", default="retrieval,e2e,guardrails")
    ap.add_argument("--dataset", default=str(EVAL / "datasets" / "retrieval.jsonl"))
    ap.add_argument("--guardrail-dataset", default=str(EVAL / "datasets" / "guardrails.jsonl"))
    ap.add_argument("--category", help="only run queries in this category")
    ap.add_argument("--judge", action="store_true", help="LLM-as-judge faithfulness scoring (needs USE_LLM=true)")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the eval DB from the CSVs")
    ap.add_argument("--update-readme", action="store_true")
    ap.add_argument("--out", default=str(RESULTS / "latest.json"))
    ap.add_argument("--min", action="append", default=[], metavar="STAGE:CONFIG:METRIC=VALUE",
                    help="fail (exit 1) if a metric is below a threshold, e.g. e2e:hybrid:hit@1=0.5")
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        ap.error(f"unknown config(s) {unknown}; choose from {list(CONFIGS)}")

    queries = load_jsonl(Path(args.dataset))
    if args.category:
        queries = [q for q in queries if q["category"] == args.category]

    apply_config(configs[0])
    setup_data(force=args.rebuild)

    report = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
              "dataset": Path(args.dataset).name, "n_queries": len(queries), "configs": {}, "details": {}}
    for name in configs:
        apply_config(name)
        print(f"\n== {name} ==")
        try:
            ensure_index()
        except Exception as e:
            print(f"  skipped: could not build index ({e})")
            continue
        report["configs"][name] = {}
        if "retrieval" in stages:
            rows = run_retrieval(queries)
            report["configs"][name]["retrieval"] = summarize(rows)
            report["details"][f"{name}/retrieval"] = rows
            s = report["configs"][name]["retrieval"]
            print(f"  retrieval  hit@1={s['hit@1']:.3f} mrr={s['mrr']:.3f} ndcg@5={s['ndcg@5']:.3f}")
        if "e2e" in stages:
            rows = run_e2e(queries, name, args.judge)
            report["configs"][name]["e2e"] = summarize(rows)
            report["details"][f"{name}/e2e"] = rows
            s = report["configs"][name]["e2e"]
            print(f"  e2e        hit@1={s['hit@1']:.3f} mrr={s['mrr']:.3f} ndcg@5={s['ndcg@5']:.3f} "
                  f"grounded={s.get('grounded_rate', 0):.0%}"
                  + (f" faithfulness={s['judge_faithfulness']:.2f}" if "judge_faithfulness" in s else ""))

    if "guardrails" in stages:
        rows, summary = run_guardrails(load_jsonl(Path(args.guardrail_dataset)))
        from app.config import get_settings
        report["guardrails"] = summary
        report["guardrail_provider"] = get_settings().guardrail_provider
        report["details"]["guardrails"] = rows
        print(f"\n== guardrails ({report['guardrail_provider']}) == "
              + " ".join(f"{k}={v:.2f}" for k, v in summary.items() if k != "cases"))

    from app.services.llm_service import get_llm_service
    usage = get_llm_service().usage
    report["llm_usage"] = {"calls": usage.calls, "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = markdown(report)
    out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print(f"\nWrote {out} and {out.with_suffix('.md')}")
    if args.update_readme:
        update_readme(md)

    failed = []
    for spec in args.min:
        target, value = spec.split("=")
        stage, config, metric = target.split(":")
        got = report["configs"].get(config, {}).get(stage, {}).get(metric)
        if got is None or got < float(value):
            failed.append(f"{target}={got} < {value}")
    if failed:
        print("\nQUALITY GATE FAILED:\n  " + "\n  ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
