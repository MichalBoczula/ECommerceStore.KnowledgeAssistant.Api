"""Replay a real conversation chain without forwarding expected answers to the model."""

from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.evaluation.judge import statistics
from knowledge_assistant.application.services.conversation import intent

from ..ingestion.json_source import read

Service = Literal["products", "invoices", "users", "payments"]


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=4000)
    sections: list[Literal["explanation", "validation", "scenario", "api_contract"]] = Field(
        min_length=1
    )
    services: list[Service] = Field(min_length=1)
    operation: str | None = None


class Dialogue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-zA-Z0-9._-]{1,100}$")
    service: Literal["products", "invoices", "users", "payments", "all"]
    turns: list[Turn] = Field(min_length=2, max_length=10)


def conversation_cases(args, corpus):
    available = {d.source.service for d in corpus.documents}
    cases = {}
    for case in TypeAdapter(list[Dialogue]).validate_python(read(args.suite)):
        if args.case_id and case.id not in args.case_id:
            continue
        if case.id in cases:
            raise ValueError("Duplicate conversation")
        for i, turn in enumerate(case.turns):
            if (
                not set(turn.services) <= available
                or (case.service != "all" and set(turn.services) != {case.service})
                or (i and not intent(turn.question))
            ):
                raise ValueError("Invalid scope or unsupported follow-up")
        cases[case.id] = case
    if (
        not cases
        or set(args.case_id) - cases.keys()
        or sum(len(c.turns) for c in cases.values()) > args.max_cases
    ):
        raise ValueError("Check IDs and total turn budget")
    return cases.values()


def evaluate_dialogues(service, client, args, dialogues, assess):
    rows = []
    successful = first = recovered = total = 0
    success = "verified" if args.offline else "pass"
    operations = {
        doc.source.id: doc.source.service
        for doc in service.corpus.documents
        if doc.kind == "api_contract"
        and doc.operation_id
        and doc.source.snapshot_id == service.corpus.snapshot_id
    }
    for case in dialogues:
        total += 1
        context = None
        history = []
        passed = []
        constraint = ""
        for index, turn in enumerate(case.turns, 1):
            row = {
                "id": case.id,
                "turn": index,
                "service": case.service,
                "expectedServices": turn.services,
            }
            rows.append(row)
            passed.append(False)
            if index > 1 and not context:
                row["outcome"] = "blocked"
                continue
            query = Query(
                question=turn.question,
                service=case.service,
                snapshot_id=service.corpus.snapshot_id,
                conversation=context,
            )
            started = perf_counter()
            try:
                answer = service.query(query)
            except Exception:
                context = None
                row["outcome"] = "query_error"
                continue
            if intent(turn.question) in {"condition", "failure"} and index > 1:
                constraint = turn.question
            previous = context
            context = answer.conversation
            if (
                not context
                or context.snapshot_id != query.snapshot_id
                or context.service != query.service
                or context.topic != case.turns[0].question
                or context.last_question != constraint
                or not context.operation_source_ids
                or len(set(context.operation_source_ids)) != len(context.operation_source_ids)
                or any(
                    sid not in operations or case.service not in ("all", operations[sid])
                    for sid in context.operation_source_ids
                )
                or (
                    previous
                    and set(context.operation_source_ids) != set(previous.operation_source_ids)
                )
                or answer.clarification_options
            ):
                context = None
                row["outcome"] = "context_mismatch"
                continue
            row.update(
                assess(
                    service,
                    client,
                    args.judge_deployment,
                    query,
                    answer,
                    started,
                    extended=args.extended_packets,
                    history=tuple(history),
                )
            )
            history.append(turn.question)
            if row["outcome"] == "invalid_evidence":
                context = None
                continue
            row["missingServices"] = sorted(set(turn.services) - set(row["citedServices"]))
            row["missingSections"] = sorted(set(turn.sections) - {s.type for s in answer.sections})
            row["operationMatched"] = not turn.operation or any(
                s.type == "api_contract"
                and f"{s.method} {s.path}" == turn.operation
                and set(s.source_ids).intersection(context.operation_source_ids)
                for s in answer.sections
            )
            passed[-1] = (
                row["outcome"] == success
                and not row["missingServices"]
                and not row["missingSections"]
                and row["operationMatched"]
            )
            if not passed[-1] and row["outcome"] == "verified":
                row["outcome"] = "structural_miss"
            row["turnPassed"] = passed[-1]
        first += passed[0]
        successful += all(passed)
        recovered += not passed[0] and passed[-1]
    return rows, {
        **statistics(rows),
        "conversations": total,
        "successfulConversations": successful,
        "firstTurnSuccesses": first,
        "firstMissLastSuccess": recovered,
        "followUpTurns": len(rows) - total,
        "successfulFollowUps": sum(r.get("turnPassed", False) for r in rows if r["turn"] > 1),
    }
