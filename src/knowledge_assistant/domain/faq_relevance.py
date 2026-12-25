"""Conservative reranking of reviewed FAQ targets. Never use a similarity as evidence."""

import re

from .faq import faq_aliases
from .models import Document
from .semantic import dictionary, words

_STOP = frozenset(
    """how what where when which why who does do did can could would should may must will is
are am be been being was were have has had need want happen happens if i we you it
that this its my their your on in the of an a to for by with from at and or as then
please show give me jak co czy kiedy gdzie mi dla przy jest w z na po""".split()
)


def features(text: str) -> set[str]:
    tokens = words(text)
    terms = set(tokens) - _STOP
    verbs = " ".join(
        w[:-1] if w.endswith("s") and dictionary.lookup("action", w[:-1]) else w for w in tokens
    )
    terms = {
        t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us")) else t
        for t in terms
    }
    for kind in ("action", "entity", "intent"):
        for concepts in dictionary.scan(kind, verbs if kind == "action" else text):
            if len(concepts) == 1:
                concept = next(iter(concepts))
                terms.add(f"{kind}:{concept.name}")
    terms.update(re.findall(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?", text))
    return terms


def similarity(query: set[str], alias: set[str]) -> float:
    protected = {"not", "no", "never", "without", "nie", "bez", "before", "after"}
    if {t for t in query if t in protected or t[0] in "+-0123456789"} != {
        t for t in alias if t in protected or t[0] in "+-0123456789"
    }:
        return 0
    actions = {t for t in query if t.startswith("action:")}
    other = {t for t in alias if t.startswith("action:")}
    if actions and other and actions.isdisjoint(other):
        return 0
    common = query & alias
    if len(common) < 3 or len({t for t in common if ":" not in t}) < 2:
        return 0
    # Sørensen–Dice overlap over distinct words and unambiguous concepts.
    return 2 * len(common) / (len(query) + len(alias))


def preferred_match(
    question: str, scoped: list[Document], hits: list[Document]
) -> tuple[Document, str | None] | None:
    """Compete across all scoped targets, promote only an already retrieved document."""
    if len(hits) < 2 or "/" in question or not any(faq_aliases(d) for d in hits):
        return None
    query = features(question)
    scores = []
    for doc in scoped:
        aliases = faq_aliases(doc)
        if aliases:
            ranked = sorted(
                ((similarity(query, features(alias)), key) for key, alias in aliases.items()),
                reverse=True,
            )
            score, key = ranked[0]
            # Multiple FAQ questions often share a contract. Never borrow another
            # question's alternatives if only the document is unambiguous.
            unique = len(ranked) == 1 or score - ranked[1][0] >= 0.15
            scores.append((score, doc, key if unique else None))
    scores.sort(key=lambda pair: pair[0], reverse=True)
    if not scores or scores[0][0] < 0.65:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.15:
        return None
    winner = scores[0][1]
    return (winner, scores[0][2]) if winner in hits else None


def preferred_source(question: str, scoped: list[Document], hits: list[Document]) -> list[Document]:
    match = preferred_match(question, scoped, hits)
    return [match[0]] if match else []
