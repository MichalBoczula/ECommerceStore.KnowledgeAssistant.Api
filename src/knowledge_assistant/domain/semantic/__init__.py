"""Bilingual vocabulary. Matches are candidates, never permission to invent a route."""

import re
from collections import defaultdict
from dataclasses import dataclass
from importlib.resources import files
from types import MappingProxyType
from typing import Literal
from unicodedata import normalize

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class _Aliases(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    en: list[str] = Field(min_length=1)
    pl: list[str] = Field(min_length=1)


Kind = Literal["action", "intent", "entity", "topic"]


@dataclass(frozen=True)
class Concept:
    kind: Kind
    name: str
    service: str | None = None


def words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", normalize("NFC", text).casefold()))


class SemanticDictionary:
    def __init__(self):
        index = defaultdict(set)
        schema = TypeAdapter(dict[str, _Aliases])
        for file in (
            "actions",
            "intents",
            "products",
            "users",
            "payments",
            "invoices",
            "products_topics",
            "payments_topics",
            "users_topics",
            "invoices_topics",
        ):
            kind: Kind = {"actions": "action", "intents": "intent"}.get(file, "entity")
            if file.endswith("_topics"):
                kind = "topic"
            content = files(__package__).joinpath(file + ".yaml").read_text(encoding="utf-8")
            aliases = schema.validate_python(yaml.safe_load(content))
            for name, group in aliases.items():
                concept = Concept(
                    kind,
                    name,
                    file.removesuffix("_topics") if kind in {"entity", "topic"} else None,
                )
                for alias in (*group.en, *group.pl):
                    key = words(alias)
                    if not key:
                        raise ValueError(f"Empty alias for {file}.{name}")
                    index[kind, key].add(concept)
        self._index = MappingProxyType({k: frozenset(v) for k, v in index.items()})
        self._width = max(len(key) for _, key in index)

    def vocabulary(self) -> frozenset[str]:
        return frozenset(word for _, phrase in self._index for word in phrase)

    def lookup(self, kind: Kind, phrase: str) -> frozenset[Concept]:
        return self._index.get((kind, words(phrase)), frozenset())

    def action_prefix(self, command: str) -> tuple[frozenset[Concept], str]:
        """Match a leading action without dropping words from the remaining target."""
        parts = command.split(maxsplit=self._width)
        for size in range(len(parts) - 1, 0, -1):
            actions = self.lookup("action", " ".join(parts[:size]))
            if actions:
                return actions, " ".join(parts[size:])
        return frozenset(), command

    def scan(
        self, kind: Kind, text: str, *, service: str | None = None
    ) -> tuple[frozenset[Concept], ...]:
        """Longest phrase per position within one category, retaining ties."""
        parts = words(text)
        result = []
        start = 0
        while start < len(parts):
            for end in range(min(start + self._width, len(parts)), start, -1):
                matches = self._index.get((kind, parts[start:end]))
                if matches and service:
                    matches = frozenset(c for c in matches if c.service == service)
                if matches:
                    result.append(matches)
                    start = end
                    break
            else:
                start += 1
        return tuple(result)


dictionary = SemanticDictionary()
