# Diagnosing answer_verification_failed on DEV

The Web request reference is the API problem trace ID. A 503 with code
`answer_verification_failed` means verification failed somewhere before delivery.
Provider outages use `service_unavailable`. Count the diagnostic once per trace
and filter to the deployed revision when comparing releases.

```kusto
ContainerAppConsoleLogs
| where TimeGenerated > ago(24h) and ContainerAppName == "ca-ecommercestore-ka-api-dev"
| where Log contains "Verification failed trace_id="
| parse Log with * "Verification failed trace_id=" traceId " reason=" reason
| summarize requests=dcount(traceId) by RevisionName, reason
```

For legacy custom tables use ContainerAppConsoleLogs_CL with ContainerAppName_s,
RevisionName_s and Log_s. Older API revisions lack the reason field.

| Reason | Check |
| --- | --- |
| model_reference | Unknown label, missing citation, wrong artifact or rule ownership |
| model_format | JSON or answer schema mismatch |
| model_completion | Incomplete, refused or missing provider output |
| assembly | The plan failed server-side assembly |
| evidence_check | Other evidence checks, including retrieval scope and dependency verification |

Foundry receives short labels scoped to one supplied evidence set. The API restores
canonical IDs before validation and rendering. A malformed completed plan or invalid
label selection can trigger one extra generation per planning call on the same evidence.
Count the log line `Retrying Foundry selection` separately to assess cost. Refusals
and incomplete responses do not trigger this repair. Failed verification still blocks
the response. No query text or provider output is needed for this diagnostic.

## Regression check

Refresh Knowledge evaluates direct Azure generation. Test the saved Foundry agent
through Web separately. Keep the same snapshot and use fresh conversations.
Start with PROD-FAQ-01, USER-FAQ-01 and PAY-FAQ-01 from evaluation/faq-en.json.
Then ask All services how to start Stripe Checkout from a new order and which
states are required. Compare citations and operations against LiveDocs, including
partial answers. Repeat the original 110 cases with up to four concurrent tabs,
recording errors, status, latency and source relevance. Track each attempt separately.
