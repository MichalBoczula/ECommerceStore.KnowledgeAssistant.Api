"""Short, request-local labels for the saved agent. Never rewrite prose or payloads."""

from copy import deepcopy

from knowledge_assistant.application.planning import AnswerPlan
from knowledge_assistant.domain.errors import ModelSelectionError


class EvidenceReferences:
    def __init__(self, body: dict):
        self.body = deepcopy(body)
        self.documents = {}
        self.sources = {}
        self.rules = {}
        self.artifacts = {}
        for i, row in enumerate(self.body["evidence"], 1):
            doc, source = f"D{i}", f"S{i}"
            self.documents[doc], row["documentId"] = row["documentId"], doc
            self.sources[source], row["sourceId"] = row["sourceId"], source
            kind = row["kind"]
            self.artifacts[doc] = ("scenario" if kind == "execution" else kind, source)
            for j, rule in enumerate(row.get("rules", []), 1):
                key = f"R{i}.{j}"
                self.rules[doc, key], rule["ruleId"] = rule["ruleId"], key

        # Execution links may point to a scenario dropped by the evidence budget.
        labels = {identity: label for label, identity in self.documents.items()}
        for row in self.body["evidence"]:
            if "matchedExpectedScenarios" in row:
                row["matchedExpectedScenarios"] = [
                    labels[key] for key in row["matchedExpectedScenarios"] if key in labels
                ]

    def restore(self, parsed: AnswerPlan) -> AnswerPlan:
        plan = parsed.model_copy(deep=True)
        for section in plan.sections:
            doc = section.document_id
            kind, source = self.artifacts.get(doc, (None, None))
            if section.type == "explanation":
                if not section.source_ids:
                    raise ModelSelectionError("An explanation needs a cited source")
            elif kind != section.type:
                raise ModelSelectionError("Missing or incompatible artifact label")
            if source and section.source_ids and source not in section.source_ids:
                raise ModelSelectionError("Artifact and source labels disagree")
            try:
                section.source_ids = [self.sources[key] for key in section.source_ids]
                section.rule_ids = [self.rules[doc, key] for key in section.rule_ids]
                if doc is not None:
                    section.document_id = self.documents[doc]
            except KeyError:
                raise ModelSelectionError("Unknown or misplaced evidence label") from None
        return plan
