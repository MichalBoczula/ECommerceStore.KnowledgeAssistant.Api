"""Paired context experiment. Keep the question, source pins and generator fixed."""

import hashlib
import math
from contextlib import ExitStack
from statistics import mean
from time import perf_counter

from openai import APIStatusError

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.evaluation.runner import checks_for
from knowledge_assistant.application.services.answer_assembler import assemble
from knowledge_assistant.application.services.context_expansion import expand_context
from knowledge_assistant.application.services.evidence_catalog import intent, policy_rules
from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
from knowledge_assistant.application.services.evidence_projection import (
    empty_body,
    encoded,
    project,
)
from knowledge_assistant.domain.errors import EvidenceVerificationError

from ..configuration.settings import Settings
from ..planning.evidence_context import EvidenceContext
from ..planning.model_planner import ModelPlanner
from ..retrieval.azure_retriever import AzureRetriever
from ..retrieval.indexing_io import write_report
from ..retrieval.local_retriever import LocalRetriever
from .command import load_inputs

ARMS = ("full", "rag", "expanded")


class Overflow(Exception):
    pass


def complete_context(question, docs):
    """Retain the planner's IDs and supply unabridged evidence in all arms."""
    body = empty_body(question, intent(question))
    ctx = EvidenceContext(body, {}, set(), {}, set(), set(), False)
    for d in docs:
        row = project(d)
        row.update(
            title=d.title,
            sourcePath=d.source.path,
            content=d.content,
            payload=d.payload,
            contentLimited=False,
        )
        if d.kind == "validation":
            rules = policy_rules(d)
            row["rules"] = [
                dict(ruleId=k, field=r.field, description=r.description) for k, r in rules.items()
            ]
            ctx.rules[d.id] = set(rules)
        if row.get("hasDocumentedExample"):
            ctx.documented_examples.add(d.id)
        elif row.get("completeRequestSchemaAvailable"):
            ctx.example_ids.add(d.id)
        ctx.document_sources[d.id] = d.source.id
        ctx.source_ids.add(d.source.id)
        body["evidence"].append(row)
    return ctx


class MeteredPlanner(ModelPlanner):
    def context_factory(self, question, documents, mapping):
        return self.context

    def _respond(self, **kwargs):
        try:
            response = super()._respond(**kwargs)
        except APIStatusError as exc:
            if exc.code in {"context_length_exceeded", "max_context_length_exceeded"}:
                raise Overflow from exc
            raise
        self.usage.append(response.usage)
        return response


def measure(usage, rates):
    if not usage or any(u is None for u in usage):
        return dict(inputTokens=None, outputTokens=None, generationUsd=None)
    inputs = sum(u.input_tokens for u in usage)
    outputs = sum(u.output_tokens for u in usage)
    cost = (inputs * rates[0] + outputs * rates[1]) / 1_000_000 if None not in rates else None
    return dict(inputTokens=inputs, outputTokens=outputs, generationUsd=cost)


def score(case, answer, docs, corpus):
    checks = checks_for(case, answer, docs, corpus)
    expect = case.expect
    rules = {r.description for s in answer.sections if s.type == "validation" for r in s.rules}
    contracts = {
        (s.operation_id, s.method, s.path) for s in answer.sections if s.type == "api_contract"
    }
    text = "\n".join(s.content for s in answer.sections if s.type in {"scenario", "explanation"})
    facts = [r in rules for r in expect.rule_texts]
    facts.extend((c.operation_id, c.method, c.path) in contracts for c in expect.contracts)
    facts.extend(t.casefold() in text.casefold() for t in expect.text_fragments)
    if expect.allure_case_ids:
        facts.append(checks["allure_cases"])
    supported = all(
        checks[k] for k in ("scope", "citations", "sources", "grounded_rules", "original_contracts")
    )
    if answer.status == "not_found" or expect.statuses == ["not_found"]:
        supported = checks["status"] and checks["not_found"] and supported
    return dict(
        factRecall=mean(facts) if facts else None,
        citationCheck=supported,
        failed=[k for k, v in checks.items() if not v],
    )


def run_arm(case, query, docs, corpus, planner, mode, max_bytes, rates, prep_ms):
    start = perf_counter()
    ctx = complete_context(query.question, docs)
    size = len(encoded(ctx.body))
    row = dict(contextBytes=size, documentIds=list(ctx.document_sources), judge=None)
    usage = []
    if isinstance(planner, MeteredPlanner):
        planner.context = ctx
        planner.usage = usage
    try:
        if size > max_bytes:
            raise Overflow
        plan = planner.plan(query.question, docs)
        answer = assemble(query, docs, plan, planner.mode, mode, corpus.is_demo)
    except Overflow:
        row["outcome"] = "context_overflow"
    except EvidenceVerificationError:
        row["outcome"] = "invalid_answer"
    else:
        row["outcome"] = "completed"
    row.update(
        latencyMs=round(prep_ms + (perf_counter() - start) * 1000, 3), **measure(usage, rates)
    )
    if planner.mode == "model" and not docs and row["outcome"] == "completed":
        # The planner abstains locally on an empty evidence catalog.
        row.update(inputTokens=0, outputTokens=0, generationUsd=0)
    if row["outcome"] == "completed":
        row.update(
            status=answer.status,
            deterministic=score(case, answer, docs, corpus),
            sections=[s.model_dump(mode="json", by_alias=True) for s in answer.sections],
            sources=[s.model_dump(mode="json", by_alias=True) for s in answer.sources],
            limitations=answer.limitations,
        )
    return row


def summarize(rows):
    completed = [r for r in rows if r["outcome"] == "completed"]
    facts = [
        r["deterministic"]["factRecall"]
        for r in completed
        if r["deterministic"]["factRecall"] is not None
    ]
    result = dict(
        completed=len(completed),
        total=len(rows),
        overflows=sum(r["outcome"] == "context_overflow" for r in rows),
        passed=sum(not r["deterministic"]["failed"] for r in completed),
        citationChecksPassed=sum(r["deterministic"]["citationCheck"] for r in completed),
        meanFactRecall=mean(facts) if facts else None,
        scoredFactsCases=len(facts),
    )
    for key in ("latencyMs", "contextBytes", "inputTokens", "outputTokens", "generationUsd"):
        values = [r[key] for r in completed]
        result["mean" + key[0].upper() + key[1:]] = (
            mean(values) if values and None not in values else None
        )
    return result


def compare(suite, corpus, retriever, planner, top_k, max_bytes, rates):
    cases = []
    for index, case in enumerate(suite.cases):
        query = Query(question=case.question, service=case.service, snapshot_id=corpus.snapshot_id)
        start = perf_counter()
        full = [d for d in corpus.documents if d.source.service == query.service]
        full_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        hits = retriever.raw_hits(query, top_k)[:top_k]
        raw_ms = (perf_counter() - start) * 1000
        expanded = expand_context(hits, corpus, query, max(2 * top_k, 12))
        expanded_ms = (perf_counter() - start) * 1000
        contexts = {
            "full": (full, full_ms),
            "rag": (hits, raw_ms),
            "expanded": (expanded, expanded_ms),
        }
        arms = {}
        # Rotate generation order to balance cold starts across cases.
        offset = index % len(ARMS)
        for name in ARMS[offset:] + ARMS[:offset]:
            docs, elapsed = contexts[name]
            arms[name] = run_arm(
                case, query, docs, corpus, planner, retriever.mode, max_bytes, rates, elapsed
            )
        signatures = {
            encoded(
                [
                    r.get(k)
                    for k in ("outcome", "status", "sections", "limitations", "deterministic")
                ]
            )
            for r in arms.values()
        }
        cases.append(
            dict(
                id=case.id,
                question=case.question,
                service=case.service,
                arms=arms,
                reviewRequired=len(signatures) > 1
                or any(
                    r["outcome"] != "completed" or r["deterministic"]["failed"]
                    for r in arms.values()
                ),
            )
        )
    summary = {name: summarize([c["arms"][name] for c in cases]) for name in ARMS}
    paired = [c for c in cases if all(r["outcome"] == "completed" for r in c["arms"].values())]
    return dict(
        pairedSummary={name: summarize([c["arms"][name] for c in paired]) for name in ARMS},
        summary=summary,
        cases=cases,
        incomplete=any(s["completed"] < len(cases) for s in summary.values()),
    )


def run_benchmark(args):
    suite, corpus = load_inputs(args)
    rates = (args.input_usd_per_million, args.output_usd_per_million)
    if (
        not 1 <= args.top_k <= 50
        or args.max_bytes < 1
        or rates.count(None) == 1
        or any(x is not None and (x < 0 or not math.isfinite(x)) for x in rates)
    ):
        raise ValueError("Invalid benchmark limits or rates")
    settings = Settings(retrieval_mode=args.retrieval_mode, generation_mode=args.generation_mode)
    with ExitStack() as stack:
        if args.retrieval_mode == "azure":
            retriever = AzureRetriever(settings, corpus)
            stack.callback(retriever.close)
        else:
            retriever = LocalRetriever(corpus)
        if args.generation_mode == "azure":
            planner = MeteredPlanner(settings)
            stack.callback(planner.close)
        else:
            planner = EvidencePlanner()
        report = compare(suite, corpus, retriever, planner, args.top_k, args.max_bytes, rates)
    report.update(
        snapshotId=corpus.snapshot_id,
        isDemo=corpus.is_demo,
        suiteId=suite.id,
        corpusSha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        suiteSha256=hashlib.sha256(args.suite.read_bytes()).hexdigest(),
        topK=args.top_k,
        expansionLimit=max(2 * args.top_k, 12),
        maxBytes=args.max_bytes,
        usdPerMillion=dict(input=rates[0], output=rates[1]),
        generator=planner.mode,
        deployment=settings.chat_deployment if planner.mode == "model" else None,
        retrieval=retriever.mode,
        searchIndex=settings.search_index if args.retrieval_mode == "azure" else None,
    )
    write_report(args.report, report)
    return report
