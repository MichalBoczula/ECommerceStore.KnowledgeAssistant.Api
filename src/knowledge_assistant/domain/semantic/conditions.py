"""Conservative bilingual predicates over documented examples, never inferred outcomes."""

import operator
import re
from dataclasses import dataclass
from decimal import Decimal

from ..models import Document

_FIELDS = {
    "amount": "amount",
    "kwota": "amount",
    "kwoty": "amount",
    "quantity": "quantity",
    "ilość": "quantity",
    "ilosc": "quantity",
    "price": "price",
    "cena": "price",
    "ceny": "price",
    "individual": "individual",
    "companies": "companies",
    "firmy": "companies",
    "signature": "signature",
    "podpis": "signature",
}
_VALUES = {
    "zero": "0",
    "zeru": "0",
    "zerowa": "0",
    "null": "null",
    "missing": "missing",
    "omitted": "missing",
    "pominięte": "missing",
    "absent": "missing",
    "empty": "empty",
    "puste": "empty",
    "pusty": "empty",
    "negative": "negative",
    "ujemna": "negative",
    "ujemne": "negative",
}
_COMPARE = {
    "=": operator.eq,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
}
_OPERATORS = {
    "less than": "<",
    "below": "<",
    "mniej niż": "<",
    "poniżej": "<",
    "greater than": ">",
    "above": ">",
    "więcej niż": ">",
    "powyżej": ">",
    "at most": "<=",
    "co najwyżej": "<=",
    "at least": ">=",
    "co najmniej": ">=",
}
_OP_PATTERN = "|".join(re.escape(o) for o in _OPERATORS)
_NUMBER = r"-?\d{1,24}(?:[.,]\d{1,12})?"
_FIELD = "|".join(_FIELDS)
_VALUE = "|".join(_VALUES)
_PAIR = re.compile(
    rf"""\b(?P<field>{_FIELD})\b["']?\s*(?:representation\s+)?
    (?:(?:is|equals|as|jest|wynosi|ma\s+wartość)\s+)?
    (?P<op><=|>=|<|>|==|=|:|{_OP_PATTERN})?\s*["']?
    (?P<value>{_NUMBER}|{_VALUE})(?!\w|[.,]\d)""",
    re.X,
)
_REVERSE = re.compile(rf"\b({_VALUE})\s+({_FIELD})\b(?!\s+(?:billing|shipping|address))")
# Only use concrete business phrases. Neither a generic failure nor a failed run
# indicates which input caused it.
_PATTERNS = {
    "duplicate_tax": (
        r"duplicate (?:company )?tax (?:id|identifier)s?|tax id (?:that s )?(?:already used|taken)"
        r"|zduplikowan\w* nip\w*|powtórzon\w* nip\w*"
    ),
    "wrong_owner": (
        r"another client s order|order (?:belongs to )?(?:a )?(?:different|another) customer"
        r"|wrong order owner|someone else s order|zamówieni\w* innego klienta"
    ),
    "missing_file": (
        r"missing (?:blob|pdf|file)|file (?:is )?(?:missing|gone)|cannot find the file"
        r"|bez pliku|brak pliku"
    ),
    "duplicate_event": (
        r"duplicate (?:notification|delivery|event)|same (?:notification|event) twice"
        r"|duplikat (?:powiadomienia|zdarzenia)"
    ),
    "invalid_signature": (
        r"(?:bad|invalid|wrong) (?:stripe )?signature"
        r"|signature (?:is invalid|wrong|fails verification)"
        r"|signature from another endpoint secret|(?:niepoprawny|błędny)\w* podpis\w*"
    ),
    "unchanged": (
        r"unchanged (?:phone )?details|same (?:phone details|data)|nothing changed"
        r"|identical payload|bez zmian"
    ),
    "repeat_delete": (
        r"repeat(?:ing)? (?:a )?(?:soft )?delete|delete (?:the )?same inactive phone again"
        r"|delete (?:an? )?(?:phone|product|item) (?:already inactive )?again|ponowne usunięcie"
    ),
    "existing_invoice": (
        r"duplicate invoice|invoice already exists|same completed order (?:for invoicing )?"
        r"(?:again|twice)|ponown\w* wystawieni\w* faktury"
    ),
    "claim_in_use": (
        r"active invoice reservation|holds the generation claim|already claimed generation"
        r"|generation (?:locked|claim contention)|zajął generowanie faktury"
    ),
}
_CASES = {name: re.compile(rf"\b(?:{pattern})\b") for name, pattern in _PATTERNS.items()}


@dataclass(frozen=True)
class Condition:
    field: str
    op: str
    value: str

    def accepts(self, example: "Condition") -> bool:
        if self.field != example.field:
            return False
        if self == example:
            return True
        if example.op != "=" or not re.fullmatch(_NUMBER, example.value):
            return False
        if self.value == "negative":
            return Decimal(example.value) < 0
        return bool(re.fullmatch(_NUMBER, self.value)) and _COMPARE[self.op](
            Decimal(example.value), Decimal(self.value)
        )


def _extract(text: str) -> set[Condition]:
    text = " ".join(text.casefold().split())
    text = re.sub(
        r"\b(?:brak|bez|brakuje) podpisu\b|\bmissing stripe signature\b", "missing signature", text
    )
    result = set()

    for match in _PAIR.finditer(text):
        if re.search(r"\b(?:not|nie|except) $", text[: match.start()]):
            continue
        field, op, raw = match.groups()
        value = _VALUES.get(raw, raw.replace(",", "."))
        op = _OPERATORS.get(op, op)
        if op in (None, ":", "=="):
            op = "="
        if op == "=" or re.fullmatch(_NUMBER, value):
            result.add(Condition(_FIELDS[field], op, value))
    for match in _REVERSE.finditer(text):
        if re.search(r"\b(?:not|nie|except) $", text[: match.start()]):
            continue
        value, field = match.groups()
        result.add(Condition(_FIELDS[field], "=", _VALUES[value]))
    plain = re.sub(r"[^\w]+", " ", text)
    for name, pattern in _CASES.items():
        if (hit := pattern.search(plain)) and not re.search(
            r"\b(?:not|nie|except) (?:a )?$", plain[: hit.start()]
        ):
            result.add(Condition("case", "=", name))
    return result


def interpret(question: str) -> Condition | None:
    if len(question) > 800 or re.search(
        r"\b(?:not|nie|except|vs|versus|compare|porównaj)\b|!=|<>", question, re.I
    ):
        return None
    conditions = _extract(question)
    if len(conditions) != 1:
        return None
    condition = conditions.pop()
    # Disjunctions of values are not single predicates. A duplicate delivery
    # can still be the sole condition when the question lists possible effects.
    if re.search(r"\b(?:or|albo|lub)\b", question, re.I) and condition.field != "case":
        return None
    return condition


def matches(condition: Condition, doc: Document) -> bool:
    """Read only explicit scenario and run text, never Allure status or attachments."""
    if doc.kind not in {"scenario", "execution"}:
        return False
    key = "text" if doc.kind == "scenario" else "name"
    lines = [doc.title]
    lines.extend(
        str(step.get(key) or "")
        for step in doc.payload.get("steps") or []
        if isinstance(step, dict)
    )
    if doc.kind == "scenario" and len(lines) == 1:
        lines.extend(doc.content.splitlines())
    return any(condition.accepts(found) for line in lines for found in _extract(line))
