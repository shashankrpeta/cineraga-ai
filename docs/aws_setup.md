# Running CineRaga AI on Amazon Bedrock

Each AWS feature is an independent config switch. The app keeps working locally with
none of them, and you can enable them one at a time and compare each against the
local baseline with `eval/run_eval.py`.

> **Cost.** Bedrock model calls are billed per token or request. The Knowledge Base's
> vector store can bill while idle: OpenSearch Serverless has a minimum hourly
> capacity charge, while Aurora pgvector or S3 Vectors cost less for a project this
> size. Delete what you created when you're done (see [Cleanup](#cleanup)).

## 1. Credentials and region

The app uses the standard AWS credential chain: `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`,
`AWS_PROFILE` (incl. SSO), or an IAM role on ECS/EC2/Lambda.

```bash
AWS_REGION=us-east-1
AWS_PROFILE=cineraga      # optional
```

Enable access to the models you plan to use in the Bedrock console (**Model access**):
your text model (e.g. Claude Haiku), `amazon.titan-embed-text-v2:0`,
`cohere.embed-multilingual-v3`, and `amazon.rerank-v1:0`. Model IDs and cross-region
inference-profile IDs vary by region, so copy the exact ID from the console into
`BEDROCK_LLM_MODEL_ID`.

## 2. Least-privilege IAM policy for the app

```json
{
  "Version": "2012-10-17",
  "Statement": [
    { "Sid": "Models", "Effect": "Allow",
      "Action": ["bedrock:InvokeModel", "bedrock:Converse"],
      "Resource": ["arn:aws:bedrock:*::foundation-model/*", "arn:aws:bedrock:*:*:inference-profile/*"] },
    { "Sid": "KnowledgeBase", "Effect": "Allow",
      "Action": ["bedrock:Retrieve"],
      "Resource": "arn:aws:bedrock:*:*:knowledge-base/<KB_ID>" },
    { "Sid": "Rerank", "Effect": "Allow",
      "Action": ["bedrock:Rerank"], "Resource": "*" },
    { "Sid": "Guardrail", "Effect": "Allow",
      "Action": ["bedrock:ApplyGuardrail"],
      "Resource": "arn:aws:bedrock:*:*:guardrail/<GUARDRAIL_ID>" }
  ]
}
```

The setup scripts need more permissions, once, from an admin identity:
`s3:PutObject` on the KB bucket, `bedrock:StartIngestionJob` / `GetIngestionJob`, and
`bedrock:CreateGuardrail` / `UpdateGuardrail` / `CreateGuardrailVersion`.

## 3. LLM via the Converse API

```bash
LLM_PROVIDER=bedrock
USE_LLM=true
BEDROCK_LLM_MODEL_ID=anthropic.claude-haiku-5-5
```

The Converse API has one request shape for every Bedrock text model, so trying Amazon
Nova or Llama is a change of model ID. Token usage is tracked per call and reported by
the eval harness.

## 4. Bedrock embeddings

```bash
EMBEDDING_PROVIDER=bedrock_titan        # Titan Text Embeddings V2, 1024-d (BEDROCK_TITAN_EMBEDDING_DIM=256|512|1024)
# or
EMBEDDING_PROVIDER=bedrock_cohere       # Cohere Embed Multilingual v3, for Telugu-script queries
make embed                              # indexes into a separate collection for this model
```

Vectors from different models aren't comparable, so each provider writes to its own
Chroma collection or pgvector table, e.g. `movie_documents__amazon_titan_embed_text_v2_0_1024`.
Switching back and forth needs no re-indexing.

Compare them:

```bash
python eval/run_eval.py --configs hybrid,titan_vector,titan_hybrid,cohere_hybrid --stages retrieval
python eval/run_eval.py --configs hybrid,cohere_hybrid --category telugu --stages retrieval
```

## 5. Knowledge Base

1. **Export documents to S3** (writes `<movie_id>.txt` plus a `.metadata.json` sidecar with
   `movie_id`, `language`, `year`, `genres` and `tmdb_rating`):
   ```bash
   cd backend
   python scripts/export_kb_documents.py --local-dir /tmp/kb_docs   # inspect first (optional)
   python scripts/export_kb_documents.py --bucket <your-bucket>
   ```
2. **Create the Knowledge Base** in the Bedrock console (*Knowledge Bases → Create → with
   vector store*):
   - Data source: S3, `s3://<your-bucket>/cineraga/documents/`
   - Chunking: **No chunking**. Each movie document is already one coherent unit, and
     chunking would split cast clues away from the title.
   - Embeddings model: Titan Text Embeddings V2 (or Cohere multilingual)
   - Vector store: quick-create (OpenSearch Serverless supports hybrid search) or an
     existing Aurora PostgreSQL / S3 Vectors store
3. **Sync** (also re-run after every data change):
   ```bash
   BEDROCK_KB_ID=<kb-id> BEDROCK_KB_DATA_SOURCE_ID=<ds-id> \
     python scripts/export_kb_documents.py --bucket <your-bucket> --start-ingestion --wait
   ```
4. **Use it**: `RETRIEVER=bedrock_kb`, `BEDROCK_KB_ID=<kb-id>`. The retriever requests
   `HYBRID` search and falls back to semantic-only if the vector store doesn't support it.
   Language filters are passed as KB metadata filters.
5. **Compare it** against the local pipeline: `python eval/run_eval.py --configs hybrid,kb`.

## 6. Reranking

```bash
RERANKER=bedrock
BEDROCK_RERANK_MODEL_ID=amazon.rerank-v1:0     # or cohere.rerank-v3-5:0
RERANK_TOP_N=30
```

## 7. Guardrails

```bash
cd backend && python scripts/create_bedrock_guardrail.py
# → GUARDRAIL_PROVIDER=bedrock, BEDROCK_GUARDRAIL_ID=..., BEDROCK_GUARDRAIL_VERSION=1
```

The guardrail ([create_bedrock_guardrail.py](../backend/scripts/create_bedrock_guardrail.py))
configures:

| policy | setting | why |
|---|---|---|
| Prompt attack | HIGH on input | jailbreaks and instruction overrides |
| Content filters | hate/insults/sexual/misconduct on; **violence LOW** | movie requests are often legitimately violent ("gangster action film") |
| Denied topics | piracy, non-movie professional advice | keeps the assistant on task and legal |
| Sensitive info | email, phone, card, IP masked; Aadhaar and PAN regexes; **NAME not masked** | actor names are the core of queries |
| Contextual grounding | grounding ≥ 0.75, relevance ≥ 0.5 | answers must be supported by the retrieved movies |

The app calls the guardrail through `ApplyGuardrail`, which is independent of the model, at three points:

- **Before the agent runs:** blocked queries never reach retrieval or the LLM.
- **Before storage:** conversation, feedback and preference text are masked.
- **On the LLM answer:** the retrieved context is the grounding source. An ungrounded
  answer is replaced by the deterministic template answer.

If Bedrock is unreachable, each check falls back to the local rules instead of failing open.

Measure it: `GUARDRAIL_PROVIDER=bedrock python eval/run_eval.py --stages guardrails`.

## Cleanup

- Knowledge Base: delete the KB **and** its vector store (an OpenSearch Serverless collection
  is not deleted with the KB), then the S3 prefix.
- Guardrail: `aws bedrock delete-guardrail --guardrail-identifier <id>`.
- Nothing else in this project creates standing AWS resources.
