# KA-17 • Semantic dictionary

The API loads eight version-controlled YAML files from
`src/knowledge_assistant/domain/semantic/` once per worker. The wheel includes all eight.
Edit the appropriate file, run the tests and deploy the API. Vocabulary changes alone
require no search index or embedding updates.

- `actions.yaml` describes verbs. The keys follow the operation action vocabulary.
- `intents.yaml` provides independent answer topics for later interpretation.
- `products.yaml`, `users.yaml`, `invoices.yaml` and `payments.yaml` own entity phrases.
  Orders and shopping carts belong to the invoices catalog.

Each concept has nonempty `en` and `pl` lists. Use a single snake_case key for each
concept. Add aliases to the existing lists. For a new operation, first publish its
OpenAPI contract. The dictionary contains no routes, methods or evidence IDs.

## Runtime scope

For a simple action and a complete entity phrase, contract lookup tries the
canonical action and resource words against the service's supplied contracts.
For example, “How can I add new mobile phone?” and “Jak dodać nowy telefon?”
can use the same documented operation. “New” qualifies an explicit create action.
“Save” has two meanings. The dictionary leaves both available and the shortcut
does not choose between them. The original matcher handles qualified questions
such as “get an invoice by order ID”. An explicit HTTP route retains precedence.
An ambiguous operation may still produce multiple candidate contracts.

`dictionary.lookup(kind, phrase)` uses a hash index after Unicode NFC normalization,
case folding and word splitting. `dictionary.scan(kind, text)` prefers the longest
phrase at each position and retains ties. This distinguishes “top mobile phones”
from “mobile phones”. Lookup has expected constant index access after tokenization.
Scanning is linear in input length for a fixed maximum phrase length. Contract
matching still examines candidate documents.

The topic index is available for later planning. This release does not change
answer profiles, rewrite free-form follow-ups or introduce fuzzy matching.
The existing model and evidence checks still apply outside direct lookups.

## Checks

Run `uv run pytest -q tests/domain/test_semantic_dictionary.py
tests/application/test_semantic_lookup.py tests/api/test_semantic_lookup_http.py`.
Exercise competing operations, missing services, ambiguous verbs and real response
source IDs when extending the dictionary.

## KA-18 • Language normalization and regression cases

The query service creates a normalized copy for follow-up resolution, retrieval
and planning. Conversation history retains the submitted question. Corrections
use unique adjacent transpositions of vocabulary words (five or more letters),
unaccented Polish forms, selected common mistakes and a few sentence openings.
Known words and ambiguous corrections are skipped. The normalizer preserves
technical tokens such as paths and quoted examples. It does not translate
entire sentences or resolve all grammatical errors.

Run `bash scripts/ci.sh test semantic` for the offline language matrix.
The pull request and main CI matrix publishes `semantic-test-results` and
requires this suite through the existing unit-test gate. Each test has an ID
such as `PROD-FAQ-01-polish` or `MULTI-13-typo`.

The checked-in dataset in `evaluation/semantic-660.json` contains 80 original
English evaluation questions (20 per service) and 30 cross-service topics.
Each row has six different phrasings covering English, casual language, broken
grammar, a typo, Polish and technical shorthand. The English or Polish version
preserves the original browser prompt. The 110 typo cases are fixed examples
with adjacent letter swaps. They are not generated during CI.

Each case checks normalization stability, a dictionary concept and retention
of a distinguishing word or fragment. The typo variants must recover the exact
English text. All 180 cross-service cases check the complete set of explicitly
named services. Single-service labels correspond to the user's chosen scope.
This suite does not measure source recall, generation quality or Foundry errors.
Use the separate DEV browser benchmark for those measurements.

## KA-19 • Automatic OpenAPI mapping

The API builds one in-memory operation map per KnowledgeService on first use.
Refresh Knowledge also builds the map after ingestion and writes
`operation-mapping.json` into the refresh diagnostics artifact on cache misses.
Inspect the snapshot, service, source ID, method, path and operation ID for each
row. Group ambiguous rows by service, action and entity. Review unmapped rows
against the OpenAPI names and vocabulary before adding aliases.

The mapper prefers the operation ID, then the static path and responsibility.
It splits camel case and treats “by” and “for” suffixes as qualifiers.
It uses method constraints and simple English plural heuristics for collections.
A POST without a recognized action stays unmapped. The report describes
heuristic candidates, not a guarantee of correct interpretation.

Only a complete action and entity with one matching contract can take the
local evidence shortcut. A scoped service must own the entity. An explicit
route, a chosen source and conversation follow-ups keep their existing paths.
Ambiguous and missing matches continue through the existing query pipeline.
A map lookup uses a hash table. Context expansion and evidence verification
can still scan the corpus. No new Azure Search fields or embeddings are needed.

## KA-20 • Structured Query Plan

After normalization and conversation resolution, the API builds an internal
QueryPlan for the effective query. It records actions, service-owned entities,
intents, requested sections, available and required services, pinned operation
candidates, subquestions and whether to synthesize a checkout answer. The
executor uses the plan for direct lookups, clarification, dependency queries,
failure investigations and scoped or cross-service retrieval.

An explicit method and path wins. A complete semantic command can include
comma-separated contract sections, for example “add handset, validation,
contract (response, request)”. Unknown qualifiers keep the full question on
the existing retrieval path. In all-services mode, competing matches require
clarification. The API validates the selected source against the same set.
Scoped searches can still return multiple contracts. Only linked policies can
supply validation rules. Missing rules produce a partial answer.

The 660 offline language cases exercise plan construction with a demo snapshot
and service fixtures. They check vocabulary, qualifiers and service scope.
Focused HTTP tests verify compound requests, missing policies and ambiguous
selection. Live retrieval and model quality still require a real refresh.

## KA-21 • Answer Mapping and Dynamic Prompt Builder

For model-backed answers the API chooses a profile from the effective query
before service-specific search hints are added. Direct contract lookups,
verified dependency answers and evidence-only responses retain their local paths.

| Priority | Profile | Example |
| --- | --- | --- |
| 1 | test-coverage | Which failed payments have Allure runs? |
| 2 | troubleshooting | Co się stanie z fakturą, gdy płatność się nie powiedzie? |
| 3 | validation-analysis | Show the required fields and validation rules. |
| 4 | cross-service-analysis | Compare checkout in Orders, Products and Payments. |
| 5 | business-flow | Opisz proces rejestracji klienta. |
| 6 | operation-explanation | How can I add a mobile phone? |

A specialized question spanning multiple services keeps its primary profile
and receives the handoff instructions. The service-specific planners can
describe only their own evidence. The server verifies references and assembles
supported relationships. Explicit section requests survive profile selection.

The API packages `infrastructure/planning/prompts_v1.yaml` with the wheel.
The prompt builder combines trusted blocks and allowed section names. User
input and documents remain in the data message. Both model transports use
the same profiles. Foundry receives extra reference-label guidance.
The semantic-interpreter block is used separately during routing.

The initial template has a separate 4,096 UTF-8 byte limit. The provider schema,
retry guidance and 64,000-byte evidence budget are separate. These are byte
limits, not token counts. The configured output token cap still applies.
Look for `knowledge_prompt` in the API logs for the template version,
profile, cross-service flag and instruction size. For a new prompt revision,
add a versioned YAML file, update VERSION and run the profile and adapter tests.

## KA-22 • Semantic fallback

In Foundry mode the API can ask the existing agent to interpret an unresolved
question before retrieval. The deterministic paths still handle exact routes,
known commands, existing clarification options, follow-ups, dependency graphs
and planned checkout investigations. Evidence and direct Azure model modes
do not run this interpreter.

The API matches dictionary entities and lexical overlap against active OpenAPI
operations. It balances the shortlist across services and sends only the
question, requested topics and up to eight labeled operation summaries. No
candidate means ordinary retrieval. The question cap is 800 characters and the
serialized data message cap is 4,096 UTF-8 bytes. The SDK timeout is eight
seconds, with zero SDK retries and at most 512 output tokens for this call.
Normal answer calls have their own budgets.

The interpreter can select, clarify or abstain. Validate the returned enum
values, profile, explicit sections, labels and required services locally.
Selected labels resolve to pinned contracts. They guide scoped retrieval
alongside the original question. The normal answer verifier still checks
citations. In all-services mode a clarification presents the candidate list.
The next request validates the selected source against the reconstructed list
without another interpretation. Scoped clarification, refusal, invalid output,
timeout and abstention preserve the earlier retrieval path.

Use knowledge_interpreter logs for the provider decision, elapsed milliseconds
and token usage when returned by the provider. knowledge_interpretation records
accepted selections. Estimate added generation cost from the deployment rates
and observed token counts. Validate live latency and answer quality separately
from offline tests, which use simulated Foundry responses.


## KA-41 • Products and Payments business topics

The additional `products_topics.yaml` and `payments_topics.yaml` files describe
Polish and English phrases for scoped retrieval. Each topic has a service and
a name. Keep facts, FAQ IDs and evidence paths out of the vocabulary.

For a new scoped question, the service tries to resolve a single business role
against the active operation map before calling the optional interpreter.
Revision ordering targets phone history. A top list uses a different operation.
A question about saving a price can refer to either creation or an update, so
both write operations may move up if already present. A listing quantity rule
alone does not establish a constraint on money.

A checkout redirect field points to session creation. A question about whether
returning changes payment state points to payment events. An invoice recovery
question can refer to a worker and gets lexical expansion without assuming an
HTTP contract. The original question still reaches the answer planner.

When a unique contract is available and search returned evidence, the API can
include that contract and promote documents explicitly linked by operation ID.
The candidate limit still applies. Missing or conflicting roles retain ordinary
routing. Exact routes, cross-service planning and follow-ups bypass this scoped
ranking step. The business vocabulary requires no new search index.

Run `pytest -q tests/domain/test_business_topics.py tests/application/test_topic_ranking.py tests/semantic`.
The language matrix checks interpretation. Use a separate live benchmark to
measure citations and answer quality.

### Payments lifecycle evidence (KA-59 through KA-61)

For a single Payments question, a unique reviewed scenario can identify a
checkout timeout, an expired session or invoice recovery after Paid. Generic
timeouts may need both reviewed scenarios because Stripe may already have
accepted the request. Specific or conflicting conditions retain normal search.
An HTTP flow must match the operation. Fulfillment uses the separately declared
worker command in the same snapshot. Neither document establishes an API edge.

The model receives selected BDD outcome fields in step order, including retry
and completion, even if a long table falls outside the text excerpt. These
are expectations. Only execution evidence describes a run.

If verification removes an entire explanation, Payments can render a documented
route or expected results using only that section's cited, in-scope documents.
The answer remains partial and retains the verification warning. Compare source
coverage, withheld explanations, payload sizes and answer quality separately
when replaying the Payments questions against a deployed snapshot.
