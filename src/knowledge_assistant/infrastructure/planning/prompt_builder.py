"""Versioned instructions. User text and evidence stay in the data message."""

from importlib.resources import files

import yaml

from knowledge_assistant.application.services.answer_mapping import AnswerMapping, Profile
from knowledge_assistant.application.services.structured_query import ANSWER_SECTIONS

VERSION = "v1"
MAX_INSTRUCTION_BYTES = 4096
_TEMPLATES = yaml.safe_load(
    files(__package__).joinpath(f"prompts_{VERSION}.yaml").read_text(encoding="utf-8")
)


def build_prompt(
    mapping: AnswerMapping,
    kinds: set[str],
    *,
    foundry: bool,
    checkout: bool = False,
    webhook: bool = False,
) -> str:
    parts = [
        f"Answer profile {mapping.profile.value} ({VERSION}).",
        _TEMPLATES["common"],
        _TEMPLATES["profiles"][mapping.profile],
    ]
    sections = sorted(ANSWER_SECTIONS.intersection(mapping.sections))
    if sections:
        parts.append("Requested topics: " + ", ".join(sections) + ".")
    if mapping.cross_service and mapping.profile != Profile.CROSS_SERVICE:
        parts.append(_TEMPLATES["profiles"][Profile.CROSS_SERVICE])
    if mapping.cross_service:
        parts.append(
            "Group related facts with the same citations in one concise explanation. "
            "Preserve requested details. Avoid repeating rendered artifacts or other scopes."
        )
    if checkout:
        parts.append(_TEMPLATES["checkout"])
    if webhook:
        parts.append(_TEMPLATES["webhook"])
    if "validation" in kinds:
        parts.append(_TEMPLATES["validation"])
    if "api_contract" in kinds:
        parts.append(_TEMPLATES["example"])
    else:
        parts.append("Leave generatedExampleJson null.")
    if foundry:
        parts.append(_TEMPLATES["foundry"])
    prompt = "\n".join(parts)
    if len(prompt.encode()) > MAX_INSTRUCTION_BYTES:
        raise RuntimeError("Answer instructions exceed the template budget")
    return prompt


def interpreter_prompt() -> str:
    return _TEMPLATES["semantic-interpreter"]
