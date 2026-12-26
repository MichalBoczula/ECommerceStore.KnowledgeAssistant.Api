# Answer evaluation

`knowledge evaluate` runs reviewed questions through the same `KnowledgeService`,
retriever, planner and assembler used by the API. Application assertions have no
HTTP/provider dependencies; the command composes adapters and publishes reports.
The optional `knowledge judge` command runs separately from these checks and the API.

## Two datasets

| Set | Purpose | Source |
| --- | --- | --- |
| `evaluation/demo-smoke.json` | Four deterministic CI regression checks. | Existing synthetic demo corpus; explicit `--allow-demo`. |
| `evaluation/products-v1.json` | 25 source-reviewed Products questions and expected facts. | Exact Products commit `71f8a59f1d2cee84a90247de305901c6cb5dc7a6`, archive SHA-256 `3778159f7c3579610bfb0fd76c0068dbe11e7e7e547c0c2a7fe251ab3d548c53`. |

The Products questions cover the combined phone-validation/create request, eight phone
rules, eleven published hardware rules, amount/pagination/filter policies, nine API
operations, four flows, an unsupported contract and an unrelated question. Expectations
were checked against the original policy messages, OpenAPI operations and flow steps;
they are not recorded model answers. The hardware policy is published without an
explicit operation link: those answers must disclose that limitation. No hardware or
money validation is inferred from the create flow.

The suite uses the **9 November Products publication** selected by LiveDocs PR #14.
All 25 questions passed in local evidence mode with 100% expected-source recall on the
complete four-service snapshot `v1-838bfd35950d4a1a1a0b`. Updating the Products commit or
archive requires reviewing the suite pins and expectations. Each query stays within its
selected service and snapshot.

## Offline use

From the repository checkout:

```bash
uv run knowledge evaluate \
  --suite evaluation/demo-smoke.json --corpus examples/demo-corpus.json \
  --allow-demo --report artifacts/evaluation/demo.json \
  --summary artifacts/evaluation/demo.md

# After verified LiveDocs ingestion; no Azure calls in this mode:
uv run knowledge evaluate \
  --suite evaluation/products-v1.json \
  --corpus artifacts/active-corpus.json \
  --ingestion-report artifacts/ingestion-report.json \
  --report artifacts/evaluation/products-local.json \
  --summary artifacts/evaluation/products-local.md
```

Both mode options default explicitly to `local` / `evidence`, even if `.env` selects
Azure for hosting. Real corpora require their successful ingestion report. Demo data
requires opt-in and cannot be substituted for a real suite. Setup validates corpus
integrity, source pins and required source paths before constructing cloud clients.
Input/output collisions are rejected. Exit codes: **0** all cases pass; **1** one or
more cases fail (report still written); **2** invalid inputs/configuration.

## Azure evaluation

After indexing the exact corpus and configuring existing Search/OpenAI settings:

```bash
# First inspect a single case to keep provider work small:
uv run knowledge evaluate \
  --suite evaluation/products-v1.json \
  --corpus artifacts/active-corpus.json \
  --ingestion-report artifacts/ingestion-report.json \
  --retrieval-mode azure --generation-mode azure --case-id products-01 \
  --report artifacts/evaluation/products-azure-one.json
```

Repeat `--case-id` to select a subset; omit it to run all 25 sequentially. Unknown IDs
fail before provider construction. Selecting Azure is explicit; it uses the existing
read-only retriever/completion-marker checks and model planner. This command never
creates an index, embeds the corpus or activates a deployment. Provider SDK retries
remain governed by their existing client configuration. A full run can incur query,
embedding and chat costs; report latency is measured, token usage/cost is not estimated.

A request-body example explicitly requested by a model case must be available and
schema-checked. The same case in evidence mode permits an honest partial answer when
no example is documented. Missing an example cannot be hidden by inventing JSON.

## What is checked

Every result checks service/snapshot/demo scope, cited evidence from the actual retrieved
set, original rule field/text/source triples, original method/path/operation/media type,
request schema and local reference definitions. Example origin and schema-validation
claims are checked against their original sources. Documented examples cannot be
silently replaced or omitted. Generated examples must validate offline; no remote
schema resolution or API execution is performed.

Each question adds expected status, section types/order, exact rule sets when specified,
required/allowed source paths, operation identity, text sentinels and evidence limits.
Expected-source recall measures required paths present **after bounded expansion** within
`maxCandidates`; it is not recall over every potentially relevant document. Explainable
failures distinguish retrieval, citations, rules, contracts, examples and other checks.
Query/provider exceptions produce a failed case without exporting exception messages.

JSON reports include suite/file hashes, corpus hash, source pins, document count,
modes, configured candidate limit, per-case result, source paths, failure keys and
latency. They omit question/answer bodies, API credentials and provider messages.
Keep reports with private source paths in an appropriate private location. Markdown
summaries show the per-case outcomes. CI uploads the synthetic report and makes its
four cases mandatory alongside existing layer/HTTP checks and Docker verification.

These assertions are factual/lexical sentinels, not a semantic truth judge. A paraphrased
flow explanation can fail a text sentinel and needs review. A known citation alone does
not establish the relevance or completeness of every sentence. Review model answers
for relevance, unsupported claims, missing facts and understandable presentation before
public demonstration. Offline success does not establish Azure/model quality.

## Measured Products baseline

[The recorded comparison](../evaluation/baselines/products-local-v1.json) used all
**189 documents** from the 26 October Products archive, with the same 25 questions and
candidate limit 12 before and after these changes. The baseline file preserves that
historical suite's pins:

| Mode | Before | After |
| --- | --- | --- |
| Local keyword + evidence | 11/25 pass | 25/25 pass |
| Expected-source recall after expansion | 84% | 100% |
| Azure retrieval / model synthesis | Not run | Not run |

The before implementation is API main commit `405530e733f005ea986ac2ff411f5be7e7ef49e1`.
The comparison uses a Products-only manifest derived from the existing audited portal
reference, yielding snapshot `v1-224872e33a099f7f2aa9`. It is not the complete deployed
four-service portal; Users' pinned archive is still an independent ingestion prerequisite.
The raw archive/corpus and full answers are not committed. To reproduce, preserve the
same Products reference in a Products-only copy of the portal manifest, ingest it with
the existing registry and exact cached ZIP, then run the command above. The original
full portal snapshot can also be evaluated when all four pinned bundles are available.

The measured fixes tokenize CamelCase operation/policy names while preserving whole
identifiers, normalize a small English action vocabulary, keep formatting words from
being the only retrieval signal, prioritize requested structured evidence, and reuse
bounded explicit relationship expansion. Evidence planning selects relevant named or
operation-linked policies, preserves explicitly requested flows, resolves exact operation
IDs and abstains when an operation lacks positive entity evidence or remains ambiguous.
This improves the small English evidence view; it does not promise general multilingual
or semantic retrieval. Azure retrieval/index contents are unchanged.

Next validation is the same Products suite against the indexed corpus in Azure/model
mode, followed by human review of those answers. Documentation refresh and public-demo
readiness follow that quality check.

## KA-14 paired context benchmark

Run the six synthetic questions offline with the deterministic evidence planner.

```bash
uv run knowledge benchmark --suite evaluation/benchmark-demo.json \
  --corpus examples/demo-corpus.json --allow-demo --report artifacts/benchmark.json
```

For generation, use the reviewed Products publication pinned in
`evaluation/benchmark-products.json`. This five-question set uses new wording
over previously reviewed facts. Recheck source pins before changing snapshots.
Use the same Azure configuration as for evaluation. Supply your deployment's
input and output USD prices per million tokens to estimate generation charges.

```bash
uv run knowledge benchmark --suite evaluation/benchmark-products.json \
  --corpus artifacts/active-corpus.json \
  --ingestion-report artifacts/ingestion-report.json \
  --retrieval-mode azure --generation-mode azure \
  --input-usd-per-million "$INPUT_RATE" --output-usd-per-million "$OUTPUT_RATE" \
  --report artifacts/products-benchmark.json
```

Use `--case-id combined` for one question first. The benchmark sends complete
selected documents, including payloads, to the configured model in Azure mode.
Run it only with evidence suitable for that deployment. The JSON report includes
answer sections and source metadata.

### Reading a comparison

- Each question uses one verified snapshot and one planner. Full uses every
  document in the selected service. RAG uses the first K hits (default 2).
  Expanded passes those same hits through the API expansion policy with a
  limit of max(12, 2K). Expansion can replace hits. Both arms share one search.
- The experiment isolates context selection. It bypasses API routing, follow-ups,
  exact shortcuts and agent retries. All arms use the same complete evidence
  representation, model instructions and assembler. Generation order rotates.
- `--max-bytes` limits the serialized evidence request (default 512000 UTF-8 bytes).
  This excludes instructions, structured output schema and output reserve.
  A byte-limit breach or provider context rejection records `context_overflow`.
  No documents are dropped to make full context fit. Exit 1 signals an incomplete
  comparison after report publication. Setup failures exit 2. Quality differences
  are recorded for review. Infrastructure tests check the offline regression floor.
- Use `pairedSummary` for comparisons across the same completed questions.
  `summary` also reports each arm independently. Latency includes selection,
  generation and assembly, charging shared search time to both retrieval arms.
  Means are per completed case. Token counts come from provider usage, including
  extra example calls. Missing usage or unconfigured prices yield null estimates.
  A local abstention with zero model calls in Azure mode costs zero generation
  tokens. Prices exclude embeddings, Search, hosting and cache discounts.
- Fact recall averages per-question coverage of expected rules, operation tuples,
  text fragments and any Allure case check. Abstention cases have no fact score.
  Citation checks cover supplied source identities, expected paths, grounded rules,
  original contracts and expected abstentions. Semantic entailment needs human
  review. `judge` remains null. Inspect `reviewRequired` cases for disagreements
  or failures, including the unsupported Products to Payroll call.

### Reviewed offline results

One run on demo-v1, seven Products documents, local keyword retrieval and the
evidence planner. All 18 arms completed. No LLM ran, so these timings and byte
counts cannot predict live token usage, cost or Azure latency.

| Strategy | Passed | Citation checks | Mean fact recall (5 cases) | Mean bytes | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 5/6 | 6/6 | 100% | 9663 | 1.46 |
| RAG | 5/6 | 5/6 | 80% | 3393 | 1.68 |
| Expanded | 4/6 | 4/6 | 65% | 3130 | 1.62 |

Manual review of both disagreements found the following.

- **flow**. Full correctly cited “Persist mobile phone” but returned partial
  because “validation” triggered an additional rule request. Both retrieval
  variants selected validation and contract evidence and missed the flow.
- **combined**. Full and raw RAG supplied the contract and three rules.
  Expansion kept the contract alone. The fixture lacks operation IDs on
  its validation policy, so the exact-route branch cannot verify a link.
  Check the real publication before changing the policy. Inferring a
  relationship from proximity risks attaching unrelated rules.

All three abstained on the unsupported dependency. The execution check uses
the observed passed status and Allure path. The demo has no verified link
from the execution to a specific BDD example. The other checks agreed on
the validation rules and the create contract.

## KA-25 cross-service replay

KA-24 recorded 14 HTTP 503 responses with `answer_verification_failed`
and one HTTP 500 with `internal_error` (MULTI-20 English). A second call
to the same deployed API for that English question returned HTTP 200
partial in 98.7 seconds. The original exception remains unidentified.

Run `uv run pytest -q tests/api/test_cross_service.py tests/api/test_investigation.py`.
The regression cases reuse the question texts with injected service failures.
They exercise containment and citation integrity independently of provider
availability. They cannot establish which exception occurred on DEV.

For both retrieval paths, a failed branch may yield HTTP 200 partial only
when another required service provides verified sections and sources.
Inspect the limitations and check that omitted services contribute no claims
or citations. Shared verification failures still abort the response.
For partial answers, find `knowledge_branch_failed` by request ID and check
service, stage and site. For HTTP 500, find `knowledge_unexpected` by the
problem trace ID. The site records exception type, filename, function and line.

After rollout, replay the MULTI variants on the same snapshot. Track partial,
answered, not found, HTTP errors and client timeouts separately. Compare the
services cited and limitations in each answer before counting it as recovered.

## KA-26 cross-service latency

The KA-24 baseline contains 180 MULTI variants. Among the 164 HTTP 200
responses, P50 was 22.81 s and nearest-rank P95 was 45.47 s. Keep the 14
verification failures, one internal error and one client timeout visible
alongside those percentiles. Use the same snapshot, questions, concurrency
and client timeout after deployment. Compare paired outcomes, cited services,
answer completeness and timing. A timeout converted to an empty or degraded
answer is not a quality improvement.

The model window spans 45 seconds from routing in a cross-service request.
Each answer call receives the remaining time as its SDK timeout and disables
automatic transport retries. The single correction for invalid Foundry output
and optional example completion require at least eight seconds remaining.
Search, network phases and cleanup may extend total elapsed time beyond this
window. Rate limiting or slow responses may produce more partial answers.
Single-service requests keep their existing SDK policy.

Find `knowledge_branch_timing` by answer request ID. Each service lists elapsed
milliseconds for its search, targeted retry and answer calls in execution
order. Parallel service durations overlap. Do not sum them as wall time.

Local comparison against KA-25 used fixed delays of 40 ms per search and
120 ms per plan, one warm-up and seven measured runs. Median elapsed time
for the two-service investigation with an invoice retry went from 367 to
209 ms. Three services each needing a replacement plan went from 567 to
325 ms. Status and ordered source IDs matched in both fixtures. These
synthetic measurements isolate scheduling effects. CI checks concurrency
with barriers so it does not depend on runner speed.

## KA-28 scoped answers and conversation replay

KA-27 used independent questions. Of 596 partial answers, 504 mentioned
a restricted model context and 15 listed that as their only limitation.
These counts cannot determine whether the user had enough information.
Keep the single-turn measurements separate from the conversation replay.

* A truncated, uncited row alone no longer downgrades an otherwise complete
  model plan. The notice remains visible. Dropped documents, truncation of
  a cited source, other reported gaps and model-declared partial status
  retain the conservative behavior.
* The compact OpenAPI response summary includes documented status codes,
  short descriptions and schema hints. Only execution evidence can establish
  what actually happened. The full contract still comes from the snapshot.
* When a scoped plan fails format or reference verification, discard it.
  A unique operation from a resolved follow-up, validated interpreter
  selection or exact FAQ alias must also be present in retrieved evidence.
  Return its locally assembled partial contract with a limitation and
  evidence mode. Never recover from a refusal, incomplete generation,
  inconsistent scope or assembly failure through this path.

After deployment, replay PROD-FAQ-11-typo, PROD-FAQ-18-casual,
INV-FAQ-07-polish, INV-FAQ-08-casual and INV-FAQ-10-polish. Only the
fourth returned 503 twice in KA-27. The original exception types are
unknown. Use the trace ID to distinguish verification stages. Count
contract-only recoveries separately from direct answers.

Pass the returned conversation into each next query. Try “Show me the
request body”, “Pokaż reguły walidacji” and “Show me the response”.
Verify operation continuity, linked rules, snapshot and source identities.
Check ambiguous choices and a snapshot change separately. Do not count
a previous answer as evidence.

## Semantic answer review (KA-32)

Run `knowledge judge` explicitly. It generates fresh answers through the local
KnowledgeService using the selected adapters. It does not call the deployed Web/API.
Standard CI and `knowledge evaluate` never invoke a live judge.

Use the same verified corpus, Search settings and Foundry agent as the target environment.
Set `KA_OPENAI_ENDPOINT` and use the existing Azure credential or `KA_OPENAI_KEY`.
Choose an Azure OpenAI deployment supporting Responses structured outputs for review,
preferably independent from the answering model. A saved Foundry agent name is not
a judge deployment. Example in PowerShell with a deployment name in `$env:KA_JUDGE_DEPLOYMENT`:

```powershell
uv run knowledge judge `
  --suite evaluation/semantic-660.json `
  --corpus artifacts/active-corpus.json `
  --ingestion-report artifacts/ingestion-report.json `
  --retrieval-mode azure --generation-mode foundry `
  --judge-deployment "$env:KA_JUDGE_DEPLOYMENT" `
  --case-id PROD-FAQ-01-english --case-id MULTI-01-polish `
  --report artifacts/evaluation/pilot.json
```

Select exact topic-variant IDs. Omitting both case filters selects the whole suite.
The command rejects more than five selected cases before constructing clients unless
you increase `--max-cases`. For a full run omit the filters, set `--max-cases 660`
and choose a new report path. The suite contains 120 variants per service plus 180
cross-service queries under `all`. Expected services are report metadata only.

Unless you select offline conversation checks, local retrieval and evidence generation still incur Azure judge charges.
Allow for generation costs plus at most one judge request per case, capped at 128000
UTF-8 input data bytes by default and 4096 output tokens. Review sends the question, answer
sections, limitations, verified bindings and cited documents to Azure with storage
disabled. Use an approved snapshot. Oversized evidence is skipped intact.

### Reading a report

Rubric `ka-32-v1` measures relevance, groundedness, completeness and citation support
on a 0 (poor), 1 (partial), 2 (good) scale. A pass requires four good grades.
Review rows have issue codes and one-based section numbers where applicable.
Compare expected and cited services separately. A documented gap can be appropriate.
The judge only sees cited evidence, so it cannot establish retrieval recall or
prove the absence of a fact elsewhere. Keep original source checks and manually
sample both passes and flagged answers before using scores for release decisions.

The summary and per-service means use graded rows only. Always compare graded counts
and outcomes alongside means. Empty answers including abstentions, invalid citations,
oversized inputs, query errors, judge errors and invalid verdicts remain ungraded.
Judge token totals reflect returned usage only. Timings separate answer and judge calls.
Reports omit raw prompts, responses and provider errors. Reports are written atomically
after the run. Exit 0 means all passed, 1 means at least one review or ungraded case,
and 2 indicates setup failure.

### KA-39 conversation replay

Run the six conversations locally against the verified four-service snapshot. This
uses no judge, Azure retrieval or answer model.

```powershell
uv run knowledge judge --conversations --offline --max-cases 13 `
  --suite evaluation/conversations.json --corpus artifacts/active-corpus.json `
  --ingestion-report artifacts/ingestion-report.json `
  --report artifacts/evaluation/conversations-local.json
```

For the synthetic CI smoke test use `--allow-demo --corpus examples/demo-corpus.json`
instead of the two corpus arguments and select `--case-id products-contract`.
For paid evaluation replace `--offline` with `--judge-deployment "$env:KA_JUDGE_DEPLOYMENT"`
and optionally select Azure retrieval and Foundry generation. Choose a separate report.
The maximum case count includes every turn. Each conversation starts fresh. The runner
chains actual returned context, checks service, snapshot, original topic, operation
identity and retained constraints, and validates citations against the corpus. It checks
expected section types, cited services and optional method/path locally. Unsupported
follow-up wording fails preflight. Unexpected clarification or lost scope stops the
chain and marks remaining turns blocked. This suite covers stable scopes, not deliberate
topic changes. Earlier questions give the judge context. It evaluates each current
answer using its own evidence and does not receive expected results.

`successfulConversations` requires all turns to meet their checks and, in paid mode,
receive a pass. `successfulFollowUps` excludes opening questions. `firstMissLastSuccess`
compares different turns and does not certify resolution of the original failure.
Offline checks never create grades. A verified partial answer can satisfy a structural
check. Compare results with the same suite, judge settings and snapshot.

### Extended evidence

Use `--extended-packets` to opt into up to 384000 UTF-8 data bytes per turn. Packets
above 128000 bytes first share identical document values by zero-based reference and
preserve round-trippable JSON content. Questions, answer sections and verified bindings
remain intact. Larger packets still return `over_budget` without a judge request.
Check `representation`, `packetBytes`, usage and model context capacity before scaling
up. A byte budget does not guarantee token fit. This mode can cost more. Compare it
separately because the judge must interpret references. It does not change online
retrieval or the input limits for answer generation.

## KA-42 FAQ source matching

Keep one primary target per FAQ. Approve an alternative only after checking that it
directly addresses the question. A shared operation, a related Allure example or
a neighbouring scenario alone is insufficient. For example, a list size policy
cannot establish a rule about zero prices. The creation contract documents input
constraints but cannot by itself establish what persisted at runtime.

Exact matches and confident paraphrases can include approved alternatives within
the retrieval limit. Ambiguous questions sharing a target do not inherit each
other's links. The FAQ retrieval report keeps `rank`, `first`, `topFive` and
`retrieved` for the current primary. `approvedRank` records the earliest approved
hit including that primary. `anyApproved` counts each question once. Older
corpora without alternatives have identical strict and inclusive scores.

Replay a complete KA-40 capture from the repository root with its original corpus:

```sh
uv run python scripts/replay-faq-citations.py --corpus data/corpus.json \
  --cases capture/cases.json --answers capture/answers > replay.json
```

This checks section citations against pinned sources and verifies the saved
`legacy` hits before reporting `primary` and `anyApproved`. Multi-service cases
still require every expected service. Missing answers count as misses.
Replay measures changes to attribution on fixed answers. Use fresh questions
and separate judge results to assess answer quality after a refresh.

## KA-43 Complementary checkout evidence

Use `supporting` for documents that answer separate parts of a question. Ingestion
resolves up to five unique references per FAQ within its service and snapshot.
They cannot overlap the primary or alternatives. Rebuild the corpus and refresh
the index to populate these links. Old snapshots continue without them.

For the Payments checkout contract the semantic matcher selects one reviewed
group. Exact routes, ambiguous topics and payment events keep ordinary routing.
The retrieval and model byte limits still apply.

| Question | Complementary evidence |
| --- | --- |
| Charge and VAT | Checkout flow and server order example. The contract supplies the reported amount description. A tax rate or rounding formula needs explicit evidence. |
| Eligibility | Accepted Created order and rejected Paid order scenarios, plus the separate payment reservation policy. |
| Money | Domain money policy, rejected EUR and fractional minor units, inclusive PLN minimum and maximum scenarios. |

In FAQ retrieval reports, `bundles.complete` requires one approved source and
every supporting document inside the candidate limit. `missingSupportingPaths`
identifies gaps. Cases without such links are excluded from `bundles.total`.
The original rank, inclusive rank and offline citation replay remain independent.
A complete retrieval set does not establish that the generated answer used
every source correctly. Review citations and factual claims separately.

## KA-45 paired Payments probe

Use the same verified, FAQ-enriched corpus and matching ingestion report for both arms.
Run from the repository root with the package installed. Choose a new report path per run.

```powershell
python scripts/compare-payment-models.py --corpus artifacts/corpus.json --ingestion-report artifacts/ingestion-report.json --report artifacts/payments-dry.json
```

This offline probe prepares English and Polish variants of PAY-FAQ-05, 06, 13, 14,
15 and 18. Repeat `--case-id` to replace the default selection (up to 24 Payments
questions). Review `approvedAvailable` before comparing generation. The script
normalizes each question, runs local keyword retrieval once and shares the same
projected evidence across both arms. The SHA-256 covers the serialized context.

Only run the following for a billable comparison. Set `KA_OPENAI_ENDPOINT` and
the required `KA_EMBEDDING_DEPLOYMENT` setting and use the standard Azure
credentials. No embedding or judge calls are made. Supply two actual deployment
names on the same endpoint via the shell variables below.

```powershell
python scripts/compare-payment-models.py --corpus artifacts/corpus.json --ingestion-report artifacts/ingestion-report.json --report artifacts/payments-live.json --live --baseline "$env:BASELINE_DEPLOYMENT" --candidate "$env:CANDIDATE_DEPLOYMENT"
```

The default pilot attempts 24 generations, alternating deployment order. Custom
example requests can trigger additional calls. Provider errors stop the run and
preserve partial results. Treat reports as private because they contain answers.
Compare verified citations, rejected outputs, missing facts, unsupported claims
and elapsed time per pair. Hide deployment names for human review. Keep the
judge fixed across arms. Repeat any apparent gains through the actual Foundry
agent and Azure hybrid retrieval before switching. Direct Azure generation
bypasses saved agent instructions and does not change the deployed agent.

The capture replay reports supporting-source coverage separately. Complete
support without an approved citation still counts as a miss for `anyApproved`.
Neither citation metric establishes factual correctness.

## KA-51 evidence ranking

The planner ranks the supplied candidate list before serializing evidence.
Exact FAQ matches come first, followed by the primary and supporting documents
of protected groups. Within a tier, the position contribution is 24 / (rank + 1)
using one-based rank. The first three hits therefore start with 12, 8 and 6
points. Intent, operation identifiers, scoped links, validation fields, titles
and the best matching FAQ alias can change that order. Repeated aliases do
not accumulate points. Equal scores retain the input order.

The weights are heuristics. The original question, document contents, byte
limits and citation verification remain unchanged. Ranking cannot recover an
absent source. Check candidate recall separately before adjusting weights.

### Offline comparison on the KA-50 snapshot

Freeze each normalized question, profile, sections and ordered document IDs
at the first scoped planning boundary. Project those same documents with
both versions of `build_context`. Use the first document from the approved
FAQ group present in `document_sources` to calculate its rank. Count missing
groups as zero for reciprocal rank and as misses for top-k. Candidate order
is measured after local retrieval and expansion, before context projection.

| Order | First | Top 3 | Present | MRR |
| --- | ---: | ---: | ---: | ---: |
| Candidate list | 297 | 364 | 449 | 0.711 |
| KA-50 projection | 131 | 199 | 449 | 0.413 |
| KA-51 projection | 315 | 383 | 449 | 0.751 |

These are development measurements on the 480 single-service variants in
`semantic-660.json` with snapshot `v1-838bfd35950d4a1a1a0b`. They include
projection probes for questions that may take a deterministic answer path.
Seven previous first-place hits moved to second. No previous top-three hit
left the top three. Multi-service questions have service-set expectations
and are excluded from this document-rank calculation. Confirm generated
answers and citations separately on DEV using the same model and snapshot.

## KA-55 · Equivalent citations

Use the original capture corpus with `scripts/replay-faq-citations.py`. The
script verifies the recorded hit before comparing it with the current reviewed
FAQ catalog. A legacy capture recorded a source path hit. Captures carrying
a separate `legacy` field recorded an approved source ID hit, verified against
the original corpus bindings. Only sources actually cited in answer sections
count. Missing responses remain misses.

| Field | Meaning |
| --- | --- |
| `originalHit` | Reproduced capture score under its original bindings |
| `primary` | Citation of the canonical source |
| `anyApproved` | Primary or explicitly reviewed FAQ alternative |
| `anyEquivalent` | Approved citation or a verified passing execution of an approved scenario |
| `citedTargets` | Cited approved source IDs in catalog order |
| `citedRuns` | Cited execution source IDs mapped to the approved BDD source IDs |

An eligible run must identify just one scenario, and that scenario must
reference the run. Both records must agree on operation, service, snapshot,
commit and bundle. A shared operation, a related Allure example or supporting
material alone cannot satisfy this check. Cross-service questions retain the
requirement to cite every expected service. No answer or citation is rewritten.

Review alternatives per question. For example, the successful checkout test
asserts zero remaining cart lines. The missing-product rejection also mentions
the cart but describes a different branch. A passed execution establishes
one observation. Use the contract for the complete HTTP interface and the
judge for claim-level correctness and language quality.

Refresh the corpus with the updated FAQ catalog to use new alternatives at
runtime. The Payments comparison reports `equivalentAvailable` separately
from actual citations. Running without `--live` only prepares inputs.
