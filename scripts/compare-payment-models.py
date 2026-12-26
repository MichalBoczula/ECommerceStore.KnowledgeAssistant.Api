"""Prepare paired Payments inputs offline. Only --live sends billable Azure requests."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from knowledge_assistant.application.errors import DependencyUnavailableError
from knowledge_assistant.application.evaluation.faq import citation_runs, faq_sources
from knowledge_assistant.application.services.answer_assembler import assemble
from knowledge_assistant.application.services.answer_mapping import map_answer
from knowledge_assistant.application.services.claim_verification import review_local
from knowledge_assistant.application.services.evidence_projection import encoded
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.infrastructure.clients.openai_client import openai_client
from knowledge_assistant.infrastructure.configuration.settings import Settings
from knowledge_assistant.infrastructure.evaluation.judge import cases
from knowledge_assistant.infrastructure.planning.evidence_context import build_context
from knowledge_assistant.infrastructure.planning.model_planner import ModelPlanner
from knowledge_assistant.infrastructure.retrieval.indexing_io import verified_corpus, write_report
from knowledge_assistant.infrastructure.retrieval.local_retriever import LocalRetriever


def generate(planner, query, docs, mapping, approved, runs):
    start = perf_counter()
    try:
        plan = planner.plan_with_profile(query.question, docs, mapping)
        answer = assemble(query, docs, plan, "model", "local_keyword", False)
        answer = review_local(answer, docs, query.question)
        cited = {sid for section in answer.sections for sid in section.source_ids}
        result = dict(
            status=answer.status,
            anyApproved=bool(approved & cited),
            anyEquivalent=bool((approved | runs.keys()) & cited),
            citedRuns={run: case for run, case in runs.items() if run in cited},
            answer=answer.model_dump(mode="json", by_alias=True),
        )
    except (EvidenceVerificationError, DependencyUnavailableError) as exc:
        result = dict(error=type(exc).__name__)
    return dict(result, elapsedMs=round((perf_counter() - start) * 1000))


def compare(args):
    corpus = verified_corpus(args.corpus, args.ingestion_report)
    suite, _ = cases(args, corpus)
    targets = faq_sources(corpus)
    by_id = {d.id: d for d in corpus.documents}
    if any(
        q.service != "payments" or key.rsplit("-", 1)[0] not in targets for key, q in suite.items()
    ):
        raise ValueError("Select Payments cases with bound FAQ sources")
    retriever = LocalRetriever(corpus)
    rows = []
    report = dict(snapshotId=corpus.snapshot_id, live=args.live, cases=rows)
    with ExitStack() as stack:
        planners = []
        if args.live:
            names = [args.baseline.strip(), args.candidate.strip()]
            if not all(names) or names[0].casefold() == names[1].casefold():
                raise ValueError("Two distinct Azure deployment names required")
            settings = Settings()
            settings.require_azure()
            client = stack.enter_context(openai_client(settings).with_options(max_retries=0))
            for name in names:
                config = settings.model_copy(
                    update={"generation_mode": "azure", "chat_deployment": name}
                )
                planners.append((name, ModelPlanner(config, client=client)))
            report["deployments"] = names
        for index, (key, original) in enumerate(suite.items()):
            query = original.model_copy(update={"question": normalize_question(original.question)})
            docs = retriever.search(query)
            mapping = map_answer(query.question)
            context = build_context(query.question, docs, mapping)
            group = targets[key.rsplit("-", 1)[0]]
            approved = {d.source.id for d in group}
            runs = citation_runs(group, by_id)
            row = dict(
                id=key,
                question=query.question,
                contextSha256=sha256(encoded(context.body)).hexdigest(),
                approvedAvailable=bool(approved & context.source_ids),
                equivalentAvailable=bool((approved | runs.keys()) & context.source_ids),
                sourceIds=sorted(context.source_ids),
                results={},
            )
            rows.append(row)
            for name, planner in reversed(planners) if index % 2 else planners:
                # Give each planner the same prebuilt evidence, including truncation decisions.
                planner.context_factory = lambda *_, fixed=context: fixed
                result = generate(planner, query, docs, mapping, approved, runs)
                row["results"][name] = result
                write_report(args.report, report)
                if result.get("error") == "DependencyUnavailableError":
                    raise SystemExit("Provider unavailable. Partial results saved.")
    write_report(args.report, report)
    print(
        len(rows),
        "pairs prepared,",
        sum(r["approvedAvailable"] for r in rows),
        "with approved evidence,",
        len(planners) * len(rows),
        "generation attempts",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--ingestion-report", type=Path, required=True)
    parser.add_argument("--suite", type=Path, default=Path("evaluation/semantic-660.json"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--baseline", default="")
    parser.add_argument("--candidate", default="")
    parser.add_argument("--case-id", action="append")
    parser.set_defaults(max_cases=24)
    args = parser.parse_args()
    if args.report.exists() or args.report.resolve() in {
        p.resolve() for p in (args.corpus, args.ingestion_report, args.suite)
    }:
        parser.error("Choose a new report path")
    args.case_id = args.case_id or [
        f"PAY-FAQ-{n:02}-{lang}" for n in (5, 6, 13, 14, 15, 18) for lang in ("english", "polish")
    ]
    compare(args)
