# Embeddings and hybrid retrieval

The operator builds an index from one successful Task 2 import. The API uses that
index to find document IDs, then reads the original evidence from the same corpus
packaged in its image. Indexing never changes the running image or active corpus.

## Configure one matching profile

Use an existing Azure OpenAI v1 endpoint and a deployed **text-embedding-3** model.
The dimensions argument requires this model family or a compatible later model. The
code does not provision a model resource or silently choose another model or tier.
Configure the non-secret values in your local `.env`, following `.env.example`:

```dotenv
KA_SEARCH_ENDPOINT=https://YOUR-SERVICE.search.windows.net
KA_SEARCH_INDEX=knowledge-v1
KA_OPENAI_ENDPOINT=https://YOUR-RESOURCE.openai.azure.com/openai/v1/
KA_EMBEDDING_DEPLOYMENT=YOUR-EMBEDDING-DEPLOYMENT
KA_EMBEDDING_DIMENSIONS=1536
KA_EMBEDDING_REVISION=1
```

The endpoint, deployment name, dimensions and explicit revision define the embedding
profile. API keys and chat deployment are excluded. Increment the revision if the model
behind an unchanged deployment name changes. A different profile cannot reuse old
cache entries or retrieve old vectors. Keep the Azure deployment's actual model
version fixed while indexing and serving a profile.

Inject `KA_OPENAI_KEY` and an indexing **admin** Search key in `KA_SEARCH_KEY` through
your secret store, or use an authorized local Azure identity. The operator needs index
creation/read/write access. Runtime receives the existing read-only Search query key
from Terraform; it never constructs an index-management client. No credentials belong
in corpus/report files, git, image layers or Docker build arguments.

## Plan without spending on embeddings

Use the complete corpus and report produced by `knowledge ingest`. Changed bytes,
snapshot, manifest or document counts fail validation before cloud clients are created.
Synthetic corpora require `--allow-demo` and an isolated test index; do not mix demo
data into the production corpus.

```bash
uv run knowledge plan-index \
  --corpus artifacts/active-corpus.json \
  --ingestion-report artifacts/ingestion-report.json \
  --cache .cache/embeddings \
  --report artifacts/index-plan.json
```

This only reads local inputs/cache. Review `indexedChunks`, `sourceDocuments`,
`uniqueEmbeddingInputs`, `cachedEmbeddingInputs`, `newEmbeddingInputs` and
`rawFloat32VectorBytes`. The last value is a lower-level data size, **not** an Azure
capacity estimate. Storage statistics after indexing determine actual usage.

The current chunk policy preserves all text tails and Unicode boundaries. Each title
plus chunk is at most 6,000 UTF-8 bytes, with 256 bytes of boundary-aligned overlap.
This is a conservative byte budget for the supported byte-BPE embedding models,
rather than a token count estimate. Sixteen bounded inputs per request keep batches
small. Actual successful input-token usage is reported from the provider response.
No tokenizer download or new runtime dependency is required.

The ignored cache stores vectors, profile hashes and input hashes without raw text.
Only exact input text under the same embedding profile is reusable. It survives
snapshot changes when text stays identical. Corrupt vectors, wrong dimensions,
non-finite/zero vectors and missing/duplicate response indices stop the operation.

## Upload and verify completion

```bash
uv run knowledge index \
  --corpus artifacts/active-corpus.json \
  --ingestion-report artifacts/ingestion-report.json \
  --cache .cache/embeddings \
  --report artifacts/index-report.json
```

Index creation happens only if the named index is absent. An incompatible existing
schema, including the earlier prototype schema, fails before embedding/upload. Select
a fresh `KA_SEARCH_INDEX` when replacing it. The application does not delete old
indexes, alter existing capacity, change a SKU or select a paid fallback.

Rows contain bounded searchable text, title, kind, scope and source-document identity/
hash plus a hidden vector. New indexes use `stored: false` to omit the extra retrievable
vector copy. Every upload sends the whole row and vector. If an earlier index stores that
copy, choose a new index name and keep the old index available for rollback. Full
`payloadJson`, duplicated component schemas, source JSON and binary attachments stay in
the authoritative corpus or source archives.

Every batch result must acknowledge every expected row ID successfully. After upload,
the command polls the scoped visible chunk count for up to 30 attempts, one second
apart. If the count has not converged, it fails without publishing a marker; rerun
using the same inputs/cache. Successful chunks and embeddings can be reused.

Only after all chunks are visible does it upload a completion marker bound to the
exact corpus and profile. The report records completion, cache hits, new embeddings,
successful provider calls/tokens, and Azure index/storage statistics. Statistics are
eventual and include other retained snapshots. A statistics outage after a successful
marker upload records null sizes, rather than falsely reporting that upload failed.
The report is replaced only on success; check its corpus/profile identifiers before
using a report retained from an earlier run.

An interrupted new snapshot cannot become queryable through this API without its
matching marker. An already completed, identical corpus/profile remains usable during
an idempotent retry. Changing inputs creates different row and marker identities;
the previous snapshot is retained until you deliberately retire it.

## Activate separately through the existing deployment flow

Review the report, then build an API image containing that exact corpus using the
existing `CORPUS_FILE` build argument. Default CI images continue to contain synthetic
demo data. Do not switch a demo image to Azure mode expecting real documents to appear.

In the Terraform repository, match these settings to the successful index operation:

```hcl
knowledge_runtime_mode       = "azure"
knowledge_search_enabled     = true
knowledge_search_index       = "knowledge-v1" # Or the verified replacement index.
knowledge_embedding_revision = "1"
```

Match `knowledge_models` endpoint, deployment names and dimensions as well. Deploy the
reviewed real-corpus image through the existing Terraform plan/apply workflow and
Azure Storage backend. This indexing code does not run Terraform or replace state.
`/health/ready` continues to check local initialization, not Azure readiness. Each
Azure query checks for the exact completed corpus/profile marker before embedding.

## Verify retrieval before enabling chat synthesis

Locally, set `KA_CORPUS_PATH` to the indexed corpus, `KA_RETRIEVAL_MODE=azure` and
`KA_GENERATION_MODE=evidence`. Start the API normally. Query through the Web proxy or
the documented `POST /api/v1/query` endpoint with the catalog's snapshot ID. This tests
retrieval and original contract hydration without a chat-model call.

| Question | Inspect |
| --- | --- |
| How does mobile phone validation work? Give me the create request contract as JSON. | Products scope; contract path/schema copied from the corpus; published policies distinguished from enforcement evidence. |
| What happens when invoice PDF generation fails? | Invoices scope; expected scenarios distinguished from execution status; unresolved source links retained as limitations. |
| What happens when checkout times out? | Payments scope; checkout/retry sources, rather than unrelated product policies. |
| Ask for behavior absent from the selected service. | Inspect missing evidence; similarity retrieval is not proof that the feature exists. |

Hybrid requests combine text and vector search with prefilters for service, snapshot,
corpus hash and embedding profile. No semantic ranker is enabled. Multiple chunk hits
collapse to one source document. Every returned ID, kind, hash and scope must match
the local corpus; unknown or stale rows fail evidence verification. The index cannot
inject replacement contracts or payloads into an answer.

Bounded one-hop expansion follows explicit operation relationships to include original
contracts, linked policies and flows. It retains the top source hits and never crosses
the selected service/snapshot. A published standalone policy is not automatically
attached to an operation. Retrieval remains a bounded subset, not a full inventory.
The existing structured answer contract and Kiota client are unchanged.

## Validation scope and source references

Offline tests exercise SDK request shapes, vector validation/cache reuse, partial
uploads, visibility failures, schema compatibility, query scoping, stale/unknown IDs,
original contract hydration and the HTTP validation-before-contract response. They
use synthetic vectors; they do **not** measure model relevance or Azure permissions.

An offline plan for the three available pinned bundles audited in Task 2 produced
528 source documents, 631 chunks, 1,492,814 input bytes including overlap, and
3,876,864 raw float32 vector bytes at 1,536 dimensions. This is a partial-source sizing
check, not an indexed or activated four-service snapshot. Users' exact pinned ZIP
still requires private Blob access. No live Azure indexing/relevance test was run.

Primary implementation references:

- [Azure hybrid search and RRF](https://learn.microsoft.com/en-us/azure/search/hybrid-search-overview).
- [Azure push indexing and batch limits](https://learn.microsoft.com/en-us/azure/search/search-what-is-data-import).
- [Azure OpenAI v1 embeddings and dimensions/input limits](https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/embeddings).

## KA-04 · Search across services

POST /api/v1/query accepts `{"service":"all","snapshotId":"demo-v1","question":"Compare checkout in Orders, Products and Payments"}`. Use the active catalog snapshot ID. The demo only contains Products. The API returns one answer with individual sources retaining their service, revision and snapshot. Orders and Invoices share the LiveDocs key `invoices`. The catalog still lists physical services only.

Filtered searches run in parallel with a separate retrieval limit per service. Before parallel answer planning, all successful searches share one selection budget (KA-08). The combined selection allows up to the configured candidate count (default 12, or 50 for an explicit endpoint matrix). Projected evidence is capped at 12,000 bytes per entry and 64,000 UTF-8 bytes across planning JSON inputs, including repeated questions and envelopes. These limits exclude system instructions, generated output and subsequent example generation.

Identical document IDs with identical content count once. Conflicting identities fail verification. Selection reserves space for one fitting result per required service whenever possible, then rotates through services, favoring different evidence kinds and operations with retrieval rank breaking ties. Original document and source IDs survive selection. The response reports excluded unique document counts per service in `limitations` and marks answers with such omissions `partial` (or `not_found` when no sections survive). Counts cover retrieved candidates only.

In Azure, budget for one search and embedding pass per service and potentially separate model planning per service. Sections are grouped by service in a stable display order. A shared operation name or result order does not prove a call between services.

When decomposition supplies a service list, searches are scoped to that list. Otherwise explicit English and Polish service mentions flag missing coverage. Without a recognized name, coverage is checked for every available service. Missing required evidence or an unavailable provider yields partial results when other evidence exists. No evidence yields not_found. A complete provider outage remains an error. Mixed snapshots, out-of-scope evidence and ambiguous citations fail the request. The single-service contract is unchanged.

## KA-09 · Cited checkout overview

Ask “Jak działa checkout?” or “What happens if checkout fails?” with `service=all`.
A leading explanation combines the cited service answers, contract errors, expected
scenarios and separately labeled Allure outcomes. The original sections retain exact
schemas, validation rules and test details. Explicit service comparisons keep their
side-by-side grouping. Direct dependency queries still use the graph alone.

Only actors with evidence in the answer participate. A verified call needs the cited
provider contract or an explicit link to its operation. Each edge cites the client
code and provider contract, plus Pact evidence when available. API failure responses
describe possible outcomes. They do not prove that a failure happened or triggered
a retry. The current snapshot lacks correlated runtime traces, so checkout overviews
are partial even with full graph coverage. Empty results remain not_found.

The overview is assembled locally from existing scoped plans and the snapshot graph.
It adds no search or model round trip and uses the existing v1 response fields.

## KA-10 · Integration verification

Every retrieved document must match the pinned corpus entry, including content and
revision. Service-local answers cannot supply graph edges. Before returning a
directed operation, the API checks the caller, provider, method, route and operation
ID against the snapshot graph. The original code, contract and applicable Pact
sources must match exactly and appear together in a cited section. Invalid evidence
fails verification even if the corresponding prose would have been withheld.

English and Polish wording patterns flag likely integration claims in local prose.
This heuristic can miss unusual wording or suppress an ordinary sentence. It never
authorizes a call. Graph-backed facts are rendered separately. When a cited checkout
flow explicitly describes the opposite direction and there is no verified reverse
edge, the answer cites both the flow and code and leaves the reciprocal call unresolved.

A failed Allure run is paired with an expected BDD scenario only through a unique
reciprocal link in the selected documents. The partial answer cites both sources
and leaves the cause open. Similar titles alone do not link records. No extra model
or search call is required.

## KA-11 · Follow-up questions

Pass the optional `conversation` object from an answer back to `POST /api/v1/query`
with the same service and snapshot. Omit it for a new conversation. It holds the topic,
latest failure or parameter condition and up to 50 operation source IDs. Previous
answers and test outcomes are never replayed as evidence. There is no server session.

For example, ask “Explain checkout for order AB-03”, “What happens if it fails?”,
then “Show me those tests”. If several operations are possible, resubmit the same
question and conversation with the chosen `operationSourceId` from `clarificationOptions`.
The API validates the choice before a fresh search. A stale snapshot returns 409.
A changed service or independent question starts a new topic.

Recognition uses English and Polish phrasing patterns for failures, responses,
parameter conditions and related tests. Test results are limited to retrieved BDD
and Allure records, filtered by available operation links and the last condition.
A failed test status alone does not demonstrate coverage of a business failure.
Unrecognized wording is handled as a standalone query. The Web client holds this
context in memory and clears it on a service or snapshot switch, catalog reload
or explicit reset.

## KA-12 · Routing and selective retries

The router runs after conversation resolution and before search. A whole HTTP
method and path, optionally with a recognized contract, response or parameter
request, uses the pinned OpenAPI snapshot and its linked examples directly.
A missing route returns `not_found`. A route shared across services requires a
choice. A route mentioned inside a larger process question remains a constraint.

Explicit all-services dependency queries use the verified graph. Explanations use
the configured retriever (Azure hybrid or local keyword). INFO events named
`knowledge_route` record the strategy, service, attempt and reason without the
question text. The v1 `retrievalMode` field continues to identify the configured
retrieval backend or the graph. Use the strategy event to identify exact lookups.

Each required service has at most two search attempts. Empty results, missing
requested validation or OpenAPI evidence and a planner returning `not_found`
can trigger one reformulation. It preserves the original constraints, scope and
snapshot. If the reformulation would exceed 4,000 characters, it is skipped.
Repeated IDs do not trigger another planning call. Provider outages, optional
services and budget omissions do not trigger retries. A late retry after planning
can only use the rejected service's slots and the remaining shared input bytes.
Supported services keep their results. Unresolved gaps yield `partial` or
`not_found` when no sections survive. A total provider outage remains an error.

## KA-13 | Payment failure and invoice eligibility

With `service=all`, ask “Can an invoice be issued if payment fails for order AB-03?”
or “Czy po nieudanej płatności można wystawić fakturę?”. The router also accepts
checkout failures with an invoice question. It checks exact routes, ambiguity and
dependency lookups first. Scoped queries and ordinary checkout questions keep
their existing paths.

A request-local LangGraph gathers evidence for Payments and Orders / Invoices,
plus Products or Users when named. It assesses document types and PL/EN text
signals and retries only unresolved scopes. These signals guide retrieval.
Only cited sources support the answer. Missing evidence is reported in
`limitations`. Even a complete set of rules cannot establish the sequence of
calls for a specific order without a correlated execution trace.

The graph allows two rounds and ten tool calls in total. Each retrieval attempt
costs one call, including failures. Each nonempty answer-planning pass reserves
one call even when local planning suffices. These are application calls, not
counts of provider HTTP requests. The shared evidence budget still applies.
No extra model is used for routing or gap detection.

Reproduce the offline example with a synthetic corpus and scripted retrieval.

```sh
uv run pytest -q tests/api/test_investigation.py -k selective_invoice_retry --log-cli-level=INFO
```

Find the `knowledge_investigation` JSON log by the response request ID. It
records template subquestions, snapshot, retrieved document IDs, cited source
IDs, gaps and budgets. It omits raw user text and document bodies.

| Step | Evidence or gap | Calls left |
| --- | --- | ---: |
| Retrieve Payments | failure | 9 |
| Retrieve Invoices | general | 8 |
| Assess | invoice_eligibility | 8 |
| Retry Invoices | rule | 7 |
| Assess | No remaining retrieval gaps | 7 |
| Plan Payments | src-failure | 6 |
| Plan Invoices | src-general, src-rule | 5 |

The fixture asserts a partial answer with both facts. Its paid-order rule
is synthetic and says nothing about the active LiveDocs snapshot.
