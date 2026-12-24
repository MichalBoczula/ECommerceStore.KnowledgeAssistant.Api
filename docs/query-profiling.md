# KA-29 query profiling

## Baseline and next experiment

KA-27 captured one client measurement per variant on DEV. Among 180 MULTI
responses, 161 reported model mode (P50 24.60 s, P95 45.11 s) and 19
reported evidence mode (P50 0.05 s, P95 3.58 s). Twelve model-mode requests
took at least 45 s, including four MULTI-30 variants. The groups have
different questions. Mode describes the final answer and does not establish
which providers ran. Historical measurements cannot identify the slow stage.

After rollout, replay those variants on the same snapshot with the same
concurrency and timeout. Keep follow-ups separate. Use the response
`requestId` or problem `traceId` to inspect the timeline. Compare the latest
finishing service, correction attempts, remaining budget, errors and cited
service coverage before changing any timeout. Group by revision during a rollout.

## Reading the timeline

Each request entering the query endpoint logs one `knowledge_profile`
summary plus `knowledge_stages` batches with up to six stages. Check the
expanded row count against `stage_count`. The ID is server-generated.
The profile has no question, conversation content, documents, raw provider
output or exception text. It uses existing INFO console logging. The extra
log volume can increase ingestion cost. No new Azure services or API calls
are required.

- `total_ms` measures server-side query work from the handler until the
  service returns or raises. It excludes authentication, request validation,
  response serialization, client transport and pre-handler cold starts.
- `start_ms` is relative to that same monotonic clock. Each `ms` is inclusive.
  `provider_ms` is the union of manifest, embedding, hybrid search and model
  intervals across scopes. It includes SDK work, request preparation, lazy
  page iteration and local hit verification. It is an estimate of time with
  provider work in flight. Never add nested or concurrent times to infer
  request latency.
- `conversation` means a context was supplied. `service` on a stage is the
  current scope. `retrieval` encloses manifest, embedding, hybrid search and
  expansion on Azure. Counts refer to embedding inputs, hydrated unique
  hits, retrieved documents, planning candidates or projected evidence.
- Model calls distinguish interpreter, generation and optional example.
  `attempt` for generation and verification starts at 1 per plan and becomes
  2 for an explicit correction. Elsewhere it numbers repeated stages in
  that scope. SDK-internal retries stay inside a single measurement.
  Token counts are included when the SDK returns numeric usage.
- `budget_ms` records available model time at dispatch. A rejected dispatch
  logs a failed model_budget stage with budget_exhausted and does not count
  as a model call. Timeout and HTTP 429 are marked timeout and throttled
  on model calls. A successful provider call can still fail verification.
  Parent and child stages can both fail. Count failed requests from
  outcome, not by summing failed stages.

## Azure Log Analytics

Run each block separately. These examples use the DEV Container App and
accept either console table layout. Adjust the time window to cover the run.

### Request latency by route

```kusto
union isfuzzy=true ContainerAppConsoleLogs, ContainerAppConsoleLogs_CL
| where TimeGenerated > ago(2h)
| extend app = strcat(column_ifexists("ContainerAppName",""),column_ifexists("ContainerAppName_s","")),
         revision = strcat(column_ifexists("RevisionName",""),column_ifexists("RevisionName_s","")),
         msg = strcat(column_ifexists("Log",""),column_ifexists("Log_s",""))
| where app == "ca-ecommercestore-ka-api-dev" and msg contains "knowledge_profile "
| extend p = parse_json(extract(@"knowledge_profile (\{.*\})",1,msg))
| summarize requests=count(), errors=countif(tostring(p.outcome)=="error"),
            partial=countif(tostring(p.outcome)=="partial"),
            p50_ms=percentile(todouble(p.total_ms),50), p95_ms=percentile(todouble(p.total_ms),95),
            provider_p95_ms=percentile(todouble(p.provider_ms),95),
            avg_model_calls=avg(todouble(p.model_calls))
  by revision, route=tostring(p.route), service=tostring(p.service), chat=tobool(p.conversation)
```

### Timeline for one request

```kusto
let target = "replace-with-request-or-trace-id";
union isfuzzy=true ContainerAppConsoleLogs, ContainerAppConsoleLogs_CL
| where TimeGenerated > ago(2h)
| extend msg = strcat(column_ifexists("Log",""),column_ifexists("Log_s",""))
| where msg contains "knowledge_stages " and msg contains target
| extend p = parse_json(extract(@"knowledge_stages (\{.*\})",1,msg))
| where tostring(p.request_id) == target
| mv-expand e = p.stages
| project start_ms=todouble(e.start_ms), end_ms=todouble(e.start_ms)+todouble(e.ms),
          duration_ms=todouble(e.ms), service=tostring(e.service), stage=tostring(e.stage),
          provider=tostring(e.provider), attempt=toint(e.attempt), ok=tobool(e.ok),
          failure=tostring(e.failure), budget_ms=toint(e.budget_ms),
          items=toint(e.count), input_tokens=toint(e.input_tokens), output_tokens=toint(e.output_tokens)
| order by start_ms asc
```
