"""Conservative spelling corrections for natural language, before retrieval."""

import re
from collections import defaultdict
from collections.abc import Iterable
from unicodedata import normalize

from . import dictionary


def _plain(word: str) -> str:
    return normalize("NFD", word.replace("ł", "l")).encode("ascii", "ignore").decode()


def correction_index(vocabulary: Iterable[str]) -> dict[str, str]:
    known = set(vocabulary)
    variants = defaultdict(set)
    for word in known:
        if len(word) >= 4:
            variants[_plain(word)].add(word)
        if len(word) < 5:
            continue
        for i in range(len(word) - 1):
            swapped = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
            variants[swapped].add(word)
    return {
        key: next(iter(values))
        for key, values in variants.items()
        if key not in known and len(values) == 1
    }


_CORRECTIONS = correction_index(dictionary.vocabulary())
# Explicitly reviewed edits beyond a single transposition. Avoid ambiguous
# Polish replacements such as "zadanie" (task) vs "żądanie" (request).
for spelling in ("zadanie", "zadania", "odpowiedz"):
    _CORRECTIONS.pop(spelling, None)
_CORRECTIONS.update(
    {
        "moidify": "modify",
        "retreive": "retrieve",
        "creat": "create",
        "responce": "response",
        "paymant": "payment",
        "invoce": "invoice",
        "moblie": "mobile",
        "telefn": "telefon",
        "moge": "mogę",
        "prosze": "proszę",
    }
)
# Protect identifiers, URLs, paths, parameter assignments and quoted examples.
_TOKEN = re.compile(r"""'[^'\n]*'|"[^"\n]*"|`[^`\n]*`|\S*[/@={}\[\]]\S*|\S*[.:-]\w+\S*|\w+""")
_PREFIX = re.compile(
    r"^(?:(?:hi|hey|hello|please|pls|could you|can you|tell me|"
    r"proszę|czy możesz|powiedz mi)[ ,]+)+",
    re.I,
)


def normalize_question(text: str) -> str:
    def correct(match: re.Match[str]) -> str:
        value = match[0]
        if not value.isalpha() or not (value.islower() or value.istitle()):
            return value
        replacement = _CORRECTIONS.get(value.casefold())
        if not replacement:
            return value
        return replacement.capitalize() if value.istitle() else replacement

    corrected = _TOKEN.sub(correct, text.strip())
    clean = _PREFIX.sub("", corrected)
    clean = re.sub(
        r"^how\s+(?:(?:can|do)\s+i\s+to|i\s+(?:can|do))\s+", "how to ", clean, flags=re.I
    )
    clean = re.sub(
        r"^how (?:i )?(?=(?:get|create|add|update|delete|modify|fetch|list)\b)",
        "how to ",
        clean,
        flags=re.I,
    )
    clean = re.sub(r"^jak mogę to ", "jak mogę ", clean, flags=re.I)
    return clean if 3 <= len(clean) <= 4000 else text
