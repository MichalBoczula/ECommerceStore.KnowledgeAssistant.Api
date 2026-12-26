# Structured answers from documented evidence

The API returns typed sections that the Web application can label and render separately.
For the original question, "Explain mobile phone validation and give me the JSON contract
to create a mobile phone," the server returns one validation section followed by the
selected API contract. Existing explanation/scenario sections follow those sections.
The frontend can number the returned array and render the contract in its JSON tree.
The public Answer/OpenAPI schema and Kiota client are unchanged by this step.

## What the model selects

The private model plan contains section types, document IDs, source IDs, documented
rule IDs and optional generated-example JSON. A validation rule ID identifies an exact
field/description in a specific retrieved policy. The plan no longer accepts arbitrary
rule text. The server checks IDs against the evidence actually supplied to the model,
then copies original rule text and citations into the public `rules` array.

| Section | Server behavior |
| --- | --- |
| `validation` | Copy selected documented rules. Merge policy selections into one section, deduplicate repeated rules and retain per-rule source IDs. |
| `api_contract` | Copy the source operation's method, path, operation ID, media type, request schema, local schema components and documented example. |
| `scenario` | Copy the selected source content. Only an Allure execution document can supply `executionStatus`; a Gherkin scenario describes expected behavior. |
| `explanation` | Accept model-written text only with known supplied citations. The language still requires relevance/semantic review; ID checks are not an entailment proof. |

Artifact titles and citations come from the source document; extra model-added citations
do not become contract/rule provenance. Unknown IDs, wrong source kinds, mismatched
scope and contradictory not-found plans fail verification. Source lookup does not
fetch an artifact at answer time or accept replacement payloads from the model.

The evidence-only planner uses the same rule-ID path. It selects an unambiguous contract
using the requested action/resource; tied candidates are not resolved by retrieval order.
It produces extracted evidence, not a generated business explanation.

## Bounded model context

The default model input budget is 64,000 UTF-8 bytes, including the question and JSON
envelope. Each evidence record has a 12,000-byte limit. These are deterministic byte
budgets, not model token counts or a promise that every possible deployment fits them.
Use a configured chat deployment that supports Responses and structured outputs.

Policies include exact rule IDs/text, operation IDs and policy role. Contracts include
the selected request schema and only transitively referenced local component schemas.
Unrelated components, duplicated original/resolved operations and full Allure payloads
are excluded. Other content has a bounded excerpt. Relationship warnings, observed
execution status and whether content was limited are supplied explicitly.

Oversized rules are omitted as complete units. The model cannot select a retrieved rule
that was omitted from its input. An oversized/unresolvable request schema remains
available for exact server hydration, while example generation is disabled for it.
Context omissions produce an explicit partial-answer limitation. No hidden schema or
contract is replaced with a guessed smaller structure.

Responses requests use the configured chat deployment and `store=false`.
When an explicitly requested example for one selected contract is missing or invalid,
the planner can make one more request with only that contract's schema and local
references. The original schema must validate the proposed JSON before it can be
included. Credentials remain in the existing server configuration.

## Examples and verification

Documented examples always take precedence over generated proposals. They are retained
even when invalid, with `exampleOrigin: openapi`, a failed/unknown verification state
and a partial-answer limitation. This preserves what the source actually documents.

Generated examples must be strict JSON: duplicate object members, non-finite numbers,
malformed content and excessive example size are rejected. Verification uses OpenAPI
3.0 or JSON Schema validation and local reference schemas with an offline registry.
Missing or external references cannot trigger a network fetch. A generated example
that fails validation or cannot be verified is omitted; the original request schema
and supported rules remain available.

`exampleOrigin` distinguishes `openapi`, `generated` and `unavailable`.
`exampleSchemaValid` is true, false or unknown. An explicit JSON `null` can be a valid
example, so consumers must use origin/verification metadata rather than truthiness.
Source import distinguishes an explicit null value from an Example Object that only
has a description/summary and supplies no value.

Successful schema checking never establishes runtime/business-rule compliance. Generated
examples carry that limitation explicitly. Do not treat one as a request that was
executed against the application.

## Missing evidence and status

The server computes status from explicit verification outcomes, not English phrases in
limitation strings. A supported contract with missing requested validation is `partial`;
supported rules survive a rejected generated example. An answer with no sections is
`not_found`. A model cannot label a nonempty answer `not_found` and have it silently
published. Section order is enforced even if the model returns another order.

A `published_only` or unspecified policy is a catalog entry. A `referenced` policy is
an explicit documentation relationship. Neither establishes that every rule executed.
Missing links to the selected operation, selected rule subsets, unresolved operation
relationships and failed/skipped/unknown cited executions have explicit limitations.
An execution's status describes its pinned run, not the currently deployed application.

Invalid/refused/incomplete structured output returns the existing 503
`answer_verification_failed` Problem Details. Provider failures return the existing 503
`service_unavailable`. Responses and logs do not include raw generated output, provider
messages, credentials or invalid values. The supported error contract is unchanged.

## Run and verify

Use the existing `KA_GENERATION_MODE=azure`, Azure OpenAI v1 endpoint and
`KA_CHAT_DEPLOYMENT` configuration. Retrieval/corpus activation remains the separate
Task 3 workflow. A local smoke check can use the synthetic corpus with local retrieval
and a configured model; the catalog and answers continue to report `isDemo: true`.
Do not present that as a live business-documentation answer.

To generate answers with a saved Foundry prompt agent, set `KA_GENERATION_MODE=foundry`,
`KA_FOUNDRY_PROJECT_ENDPOINT` and `KA_FOUNDRY_AGENT_NAME`. Pin the tested version on the
agent endpoint in Foundry. The caller needs the `Foundry Agent Consumer` role on that
agent. In Azure Container Apps, grant it to the API's managed identity. The API includes
the JSON schema in the developer message. The agent endpoint owns its response format.
The API validates the returned JSON and evidence IDs before rendering links from the corpus.
Configure `KA_MAX_OUTPUT_TOKENS` to cap the response, including reasoning tokens. The default is
`6000`. To evaluate the saved agent, use `knowledge evaluate --generation-mode foundry`
with the usual corpus and suite arguments.

```bash
uv sync --locked
uv run pytest -q
uv run knowledge export-contract
```

The automated suite uses simulated model responses to verify request shape, known-ID
selection, section ordering, original rule/contract hydration, context limits, example
verification, refusal/incomplete handling and safe HTTP failures. It does not measure
the deployed model's relevance, prompt-injection resistance or semantic correctness.
Run representative questions against the configured Azure deployment before treating
model synthesis as validated. No live Azure model call or deployment was performed
while implementing this step.

The implementation follows the official [OpenAI Structured Outputs documentation](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses),
including explicit refusal/incomplete handling and the distinction between a valid
structured shape and a semantically correct answer.

## KA-06 · Dependency questions

Use `service=all` and the active snapshot ID. An explicit dependency query such as
“How does Payments depend on Products?” uses `retrievalMode=dependency_graph`.
The catalog continues to describe the configured document search backend. Update
clients which validate the answer enum before using the new mode.

The graph is built lazily from KA-05 bindings. Breadth-first traversal returns
one shortest directed path (up to three hops) and preserves parallel operations
on each pair. A direct call question searches only one hop. Impact queries
walk backwards but keep caller → provider arrows. A service-level path cannot
establish an execution sequence, shared transaction or operation-level causality.

Each optional `dependencyEdges` entry includes caller, provider, method, path,
operation ID and source IDs. GitHub links point at the pinned caller lines or
provider Pact. The archive digest identifies the service snapshot bundle, not
the Git blob. Missing paths never fall back to a model. Missing requested branches
give partial results when another branch is supported. Single-service queries
continue through their original pipeline. The intent rules cover explicit
English and Polish dependency questions, not general compound query planning.

## KA-07 · Checkout query planning

Select `service=all` and an active snapshot. For example, ask “What if checkout
fails with HTTP 504 for order A-12 without retrying the payment?” or “Co jeśli
podczas checkout płatność dla zamówienia A-12 zostanie odrzucona bez ponowienia?”.

A deterministic PL/EN planner scopes checkout searches to Orders / Invoices,
Products and Payments, adding Users when named. It preserves the original
question and identifiers alongside the service focus. At the request length
limit the original text takes priority over extra search hints. The optional
`subquestions` list shows planned scope, including services missing from the
snapshot. A subquestion is not evidence that a step ran. No additional model
call is used for planning. Service answers remain independently cited.

For ambiguous single contract questions, e.g. “Show the payment response”,
the API can return `partial` with `clarificationOptions` before retrieval.
This covers competing methods on the same path, payment vs hosted checkout
and invoice read variants. The options come from current OpenAPI sources.
Resubmit the same question, service and snapshot with `operationSourceId`
set to the selected option's `sourceId`. The server recomputes the candidates
and rejects a source outside the choices. No session is needed. A stale
snapshot still returns 409. Explicit comparisons, operation references and
single-service requests retain their existing handling.

## KA-54 · Source hierarchy

Before applying the model input byte limit, the planner promotes sources
according to the requested claim. Exact FAQ matches and reviewed source groups
retain their positions at the front. The next preferences apply only within
the same service, snapshot and operation as the explicitly named contract
or the leading retrieval result. Ambiguous anchors retain the original ranking.

| Question | Preferred evidence |
| --- | --- |
| HTTP request, response or schema | OpenAPI contract |
| Validation | Referenced policy for the operation |
| Contract and validation | One of each, keeping the stronger match first |
| Documented process | Flow description |
| Expected behavior | BDD scenario matching the stated condition |
| Observed result | Allure execution with a recorded status |

For a question about a specific input, the matching example supports the
primary source. For test questions, a scenario and a run are promoted as a
pair only when the scenario lists the run and the run identifies that single
scenario. Matching titles alone cannot establish that relationship.

Ranking only rearranges retrieved evidence. It leaves citation checks and
byte limits in place. The model is instructed to describe conflicting
evidence and mark unresolved claims as partial. Compare model answers
separately from local source ranks.

## Scoped document lookups

The `documented_lookup` route answers two narrow questions directly from
the active snapshot. It skips search and model planning and uses the
standard answer assembler, source checks and conversation handling.

- An invoice lookup by order identifier requires a unique operation mapped
  to the invoice by-order role. The contract supplies the path and parameters.
- A CPU or GPU presence question requires one Products policy covering every
  requested component. Only the matching rules are shown. The answer stays
  partial because a value constraint alone cannot establish what happens
  when a JSON property is omitted or whether the write executes the policy.

Additional intents, ambiguous sources and incomplete coverage leave the
usual planning path in place. Follow-ups and multi-service questions keep
their existing routing. Unverified model output can still fail verification.
