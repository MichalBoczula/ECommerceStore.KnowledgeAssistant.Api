"""Keep service-local prose separate from verified integration claims."""

import re
from unicodedata import normalize

from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Document

from ..contracts import Answer, ExplanationSection
from .dependency_answers import dependency_sources
from .payment_outcomes import payment_summary
from .query_planning import named_services, polish_question

# These patterns can withhold prose. They can never authorize an integration.
_RELATION = re.compile(
    r"[-=]+>|<[-=]+|[→←↔⇒⟶]|\b(?:"
    # Local EF persistence in a flow step. Keep qualified targets like SaveChanges.Payments.
    r'(?:calls?|called|calling)(?! SaveChanges(?:Async)?(?:\(\))?(?:$|[";,!?]|\.(?:$|["\s])))|'
    r"invok\w*|depends?|dependency|dependencies|"
    r"downstream|upstream|sends?\b.*?\bto|forwards?\b.*?\bto|delegat\w*|"
    r"connects? to|communicates? with|requests?\b.*?\bfrom|publishes? to|"
    r"wywo[łl]\w*|zale[zż]y od|zale[zż]no[śs]\w*|odpyt\w*|korzysta\w* z|wysy[łl]\w*\b.*?\bdo|"
    r"przekaz\w*\b.*?\bdo|komunikuje si[eę] z)\b",
    re.I | re.S,
)


def integration_text(text: str) -> bool:
    text = " ".join(normalize("NFKC", text).split())
    # Ordinary business terms such as "payment for an order" do not imply a call.
    services = named_services(text)
    plural = re.findall(r"\b(?:orders|invoices|payments|products|users)\b", text, re.I)
    return bool(_RELATION.search(text)) or (
        len(services) > 1 and len(set(map(str.lower, plural))) > 1
    )


def review_local(answer: Answer, documents: list[Document], question: str) -> Answer:
    # Validate citations in assemble before filtering, including rejected sections.
    pl = polish_question(question)
    note = (
        "Pominięto opis zależności bez potwierdzenia w źródłach tej usługi."
        if pl
        else "A service-local explanation could not establish a dependency and was withheld."
    )
    filtered = [item for item in answer.limitations if not integration_text(item)]
    withheld = len(filtered) != len(answer.limitations)
    for section in answer.sections:
        if not isinstance(section, ExplanationSection):
            continue
        if integration_text(section.title):
            section.title = "Informacje o usłudze" if pl else "Service details"
            withheld = True
        if integration_text(section.content):
            # Preserve complete local sentences, never a fragment of a claim.
            sentences = re.split(r"(?<=[.!?])\s+", section.content)
            kept = [line for line in sentences if not integration_text(line)]
            safe = " ".join(kept)
            section.content = safe if safe and not integration_text(safe) else note
            withheld = True
        if integration_text(section.title + " " + section.content):
            section.title = "Niepotwierdzona zależność" if pl else "Unverified dependency"
            section.content = note
            withheld = True
        # A local expectation can be shown independently of a rejected integration.
        # Never reinstate model text or infer a new edge from an artifact.
        if section.content == note and answer.service == "payments":
            cited = [
                d
                for d in documents
                if d.source.id in section.source_ids
                and d.source.service == answer.service
                and d.source.snapshot_id == answer.snapshot_id
            ]
            if (
                len(cited) == len(set(section.source_ids))
                and (summary := payment_summary(question, cited, pl))
                and not integration_text(summary)
            ):
                section.title = "Udokumentowane fakty" if pl else "Documented facts"
                section.content = summary
    if withheld:
        answer.limitations = [*filtered, note]
        if answer.sections:
            answer.status = "partial"

    return _review_runs(answer, documents, pl)


def _review_runs(answer: Answer, documents: list[Document], pl: bool) -> Answer:
    # A failed run contradicts a blanket claim of successful coverage. Only join
    # a unique, reciprocal BDD/Allure match in the selected retrieval budget.
    cited = {sid for section in answer.sections for sid in section.source_ids}
    cases = {doc.id: doc for doc in documents if doc.kind == "scenario"}
    for run in documents:
        if run.kind != "execution" or run.payload.get("status") != "failed":
            continue
        ids = run.payload.get("scenarioDocumentIds", [])
        case = (
            cases.get(ids[0])
            if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], str)
            else None
        )
        if not case or run.id not in case.payload.get("executionDocumentIds", []):
            continue
        refs = [case.source, run.source]
        if not any(s.id in cited for s in refs):
            continue
        message = (
            "Scenariusz BDD opisuje oczekiwane zachowanie, ale powiązany test Allure "
            "zakończył się niepowodzeniem. Przyczyna rozbieżności pozostaje nieustalona."
            if pl
            else "BDD describes expected behavior, but the linked Allure test failed. "
            "The cause of the discrepancy remains unresolved."
        )
        if not all(s.id in cited for s in refs):
            answer.sections.append(
                ExplanationSection(
                    type="explanation",
                    title="Rozbieżność BDD i Allure" if pl else "BDD and Allure discrepancy",
                    content=message,
                    source_ids=[s.id for s in refs],
                )
            )
            for source in refs:
                if source not in answer.sources:
                    answer.sources.append(source)
        if message not in answer.limitations:
            answer.limitations.append(message)
        answer.status = "partial"
    return answer


def verify_edges(answer: Answer, graph: DependencyGraph) -> Answer:
    """Require the exact directed operation, code, provider and optional Pact citations."""
    sources = {s.id: s for s in answer.sources}
    if (
        answer.snapshot_id != graph.snapshot
        or len(sources) != len(answer.sources)
        or any(s.snapshot_id != graph.snapshot for s in answer.sources)
        or any(not set(s.source_ids) <= sources.keys() for s in answer.sections)
    ):
        raise EvidenceVerificationError("Invalid integration citation scope")
    for claim in answer.dependency_edges:
        matches = [
            edge
            for edge in graph.links.get((claim.caller, claim.provider), ())
            if (edge.method, edge.path, edge.operation_id)
            == (claim.method, claim.path, claim.operation_id)
        ]
        if len(matches) != 1:
            raise EvidenceVerificationError("Unverified call direction or operation")
        refs = dependency_sources(graph, matches[0])
        if (
            claim.source_ids != [s.id for s in refs]
            or any(sources.get(s.id) != s for s in refs)
            or not any(set(claim.source_ids) <= set(s.source_ids) for s in answer.sections)
        ):
            raise EvidenceVerificationError("Unverified integration provenance")
    return answer


# Only explicit statements in cited flow documents can disagree with the code.
# A model paraphrase, two co-occurring names or a reciprocal integration do not suffice.
_DIRECTION = re.compile(
    r"\b(orders|invoices|payments|products|users)\s*"
    r"(?:->|→|\b(?:calls|invokes|wywołuje|wywoluje)\b)\s*"
    r"(orders|invoices|payments|products|users)\b",
    re.I,
)


def flag_direction_conflicts(
    answer: Answer, graph: DependencyGraph, selected: dict[str, list[Document]], pl: bool
) -> None:
    cited = {sid for section in answer.sections for sid in section.source_ids}
    for docs in selected.values():
        for doc in docs:
            if doc.kind != "flow" or doc.source.id not in cited:
                continue
            for match in _DIRECTION.finditer(doc.content):
                a, b = [name.lower().replace("orders", "invoices") for name in match.groups()]
                if graph.links.get((a, b)):
                    continue
                opposite = [
                    edge
                    for edge in answer.dependency_edges
                    if (edge.caller, edge.provider) == (b, a)
                ]
                if not opposite:
                    continue
                message = (
                    "Opis procesu wskazuje inny kierunek niż kod klienta. "
                    "Nie potwierdzono, czy istnieje również wywołanie zwrotne."
                    if pl
                    else "The flow describes a different direction from the client code. "
                    "Whether a reciprocal call exists remains unresolved."
                )
                refs = [doc.source.id, *(sid for edge in opposite for sid in edge.source_ids)]
                answer.sections.append(
                    ExplanationSection(
                        type="explanation",
                        title="Rozbieżność źródeł" if pl else "Conflicting sources",
                        content=message,
                        source_ids=list(dict.fromkeys(refs)),
                    )
                )
                if message not in answer.limitations:
                    answer.limitations.append(message)
                answer.status = "partial"
                break
