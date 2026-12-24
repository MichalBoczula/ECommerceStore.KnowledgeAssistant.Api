"""Translate query intent into bounded answer guidance shared by model adapters."""

import re
from dataclasses import dataclass
from enum import StrEnum

from knowledge_assistant.domain.semantic import dictionary

from .query_planning import checkout_flow, mentions_failure, named_services
from .structured_query import ANSWER_SECTIONS, QueryPlan


class Profile(StrEnum):
    OPERATION = "operation-explanation"
    FLOW = "business-flow"
    VALIDATION = "validation-analysis"
    CROSS_SERVICE = "cross-service-analysis"
    FAILURE = "troubleshooting"
    TESTS = "test-coverage"


@dataclass(frozen=True)
class AnswerMapping:
    profile: Profile
    sections: tuple[str, ...]
    cross_service: bool
    model_deadline: float | None = None


def map_answer(question: str, plan: QueryPlan | None = None) -> AnswerMapping:
    # Decide from the original question before checkout subquestions add their own terms.
    if plan:
        question = plan.query.question
        topics = plan.intents
        sections = plan.sections
        cross = plan.route in ("cross_service", "investigate", "dependencies") and (
            len(plan.questions) > 1 or len(named_services(question)) > 1
        )
    else:
        topics = tuple(
            dict.fromkeys(c.name for group in dictionary.scan("intent", question) for c in group)
        )
        sections = tuple(t for t in topics if t in ANSWER_SECTIONS)
        cross = len(named_services(question)) > 1

    if {"scenarios", "executions"}.intersection(topics) or re.search(
        r"\b(tests?|tested|testy|testów|testowane|scenariusz\w*|scenarios?)\b", question, re.I
    ):
        profile = Profile.TESTS
    elif "errors" in topics or mentions_failure(question) or (plan and plan.route == "investigate"):
        profile = Profile.FAILURE
    elif "validation" in topics or re.search(r"\b(validat\w*|walidac\w*)\b", question, re.I):
        profile = Profile.VALIDATION
    elif cross or "dependencies" in topics:
        profile = Profile.CROSS_SERVICE
    elif "flow" in topics or checkout_flow(question):
        profile = Profile.FLOW
    else:
        profile = Profile.OPERATION
    return AnswerMapping(profile, sections, cross)
