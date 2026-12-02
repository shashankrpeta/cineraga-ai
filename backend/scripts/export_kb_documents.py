#!/usr/bin/env python3
"""scripts/export_kb_documents.py — Publish movie search documents as a Bedrock Knowledge Base data source.

For each movie it writes two S3 objects:
    s3://<bucket>/<prefix><movie_id>.txt                 the rich search document
    s3://<bucket>/<prefix><movie_id>.txt.metadata.json   {"metadataAttributes": {...}}

The metadata sidecar lets the KB filter by language/year/genre at query time and lets
app/services/kb_retriever.py map every hit back to a movie row.

Usage:
    # dry run: write the files locally to inspect them
    python scripts/export_kb_documents.py --local-dir /tmp/kb_docs

    # upload, then start a KB ingestion (sync) job and wait for it
    python scripts/export_kb_documents.py --bucket my-bucket --start-ingestion --wait

Bucket, prefix, KB id and data source id default to KB_S3_BUCKET, KB_S3_PREFIX,
BEDROCK_KB_ID and BEDROCK_KB_DATA_SOURCE_ID.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config import get_settings  # noqa: E402
from app.db.database import init_db, SessionLocal  # noqa: E402
from app.db.models import Movie, MovieSearchDocument  # noqa: E402
from app.utils.logging import get_logger  # noqa: E402

logger = get_logger("export_kb_documents")


def build_objects():
    """Yield (key_stem, document_text, metadata_json) for every movie with a search document."""
    init_db()
    db = SessionLocal()
    try:
        rows = db.query(MovieSearchDocument, Movie).join(Movie, Movie.id == MovieSearchDocument.movie_id).all()
        for doc, movie in rows:
            meta = {
                "metadataAttributes": {
                    "movie_id": movie.id,
                    "title": movie.title,
                    "language": movie.language or "",
                    "year": int(movie.year or 0),
                    "genres": [g.lower() for g in (movie.genres or [])],
                    "tmdb_rating": float(movie.tmdb_rating or 0.0),
                }
            }
            yield movie.id, doc.document_text, json.dumps(meta, ensure_ascii=False)
    finally:
        db.close()


def main():
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", default=s.kb_s3_bucket)
    ap.add_argument("--prefix", default=s.kb_s3_prefix)
    ap.add_argument("--local-dir", help="write files here instead of S3 (dry run)")
    ap.add_argument("--start-ingestion", action="store_true", help="start a KB sync job after upload")
    ap.add_argument("--kb-id", default=s.bedrock_kb_id)
    ap.add_argument("--data-source-id", default=s.bedrock_kb_data_source_id)
    ap.add_argument("--wait", action="store_true", help="wait for the ingestion job to finish")
    args = ap.parse_args()

    objects = list(build_objects())
    if not objects:
        logger.error("No search documents found. Run build_search_documents.py first.")
        sys.exit(1)

    if args.local_dir:
        os.makedirs(args.local_dir, exist_ok=True)
        for stem, text, meta in objects:
            with open(os.path.join(args.local_dir, f"{stem}.txt"), "w", encoding="utf-8") as f:
                f.write(text)
            with open(os.path.join(args.local_dir, f"{stem}.txt.metadata.json"), "w", encoding="utf-8") as f:
                f.write(meta)
        logger.info(f"Wrote {len(objects)} documents (+ metadata) to {args.local_dir}")
        return

    if not args.bucket:
        ap.error("--bucket (or KB_S3_BUCKET) is required unless --local-dir is given")

    from app.services.aws import get_client
    s3 = get_client("s3")
    prefix = args.prefix if args.prefix.endswith("/") or not args.prefix else args.prefix + "/"
    for stem, text, meta in objects:
        s3.put_object(Bucket=args.bucket, Key=f"{prefix}{stem}.txt",
                      Body=text.encode("utf-8"), ContentType="text/plain; charset=utf-8")
        s3.put_object(Bucket=args.bucket, Key=f"{prefix}{stem}.txt.metadata.json",
                      Body=meta.encode("utf-8"), ContentType="application/json")
    logger.info(f"Uploaded {len(objects)} documents to s3://{args.bucket}/{prefix}")

    if args.start_ingestion:
        if not (args.kb_id and args.data_source_id):
            ap.error("--start-ingestion needs --kb-id and --data-source-id (or BEDROCK_KB_ID / BEDROCK_KB_DATA_SOURCE_ID)")
        agent = get_client("bedrock-agent")
        job = agent.start_ingestion_job(knowledgeBaseId=args.kb_id, dataSourceId=args.data_source_id)
        job_id = job["ingestionJob"]["ingestionJobId"]
        logger.info(f"Started ingestion job {job_id}")
        while args.wait:
            j = agent.get_ingestion_job(knowledgeBaseId=args.kb_id, dataSourceId=args.data_source_id,
                                        ingestionJobId=job_id)["ingestionJob"]
            status = j["status"]
            if status in ("COMPLETE", "FAILED", "STOPPED"):
                logger.info(f"Ingestion {status}: {j.get('statistics')}")
                if status != "COMPLETE":
                    logger.error(f"Failure reasons: {j.get('failureReasons')}")
                    sys.exit(1)
                break
            time.sleep(10)


if __name__ == "__main__":
    main()
