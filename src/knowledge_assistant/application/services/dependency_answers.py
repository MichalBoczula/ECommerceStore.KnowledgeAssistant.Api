"""Answer explicit topology questions from the verified graph without model inference."""

import re
from hashlib import sha256
from uuid import uuid4

from knowledge_assistant.domain.dependencies import Dependency
from knowledge_assistant.domain.dependency_graph import MAX_HOPS, DependencyGraph
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Source

from ..contracts import Answer, DependencyEdge, ExplanationSection, Query
from .query_planning import SERVICE_NAMES

_SERVICE_OBJECT = "|".join(pattern for _, pattern in SERVICE_NAMES.values())
# A value or transaction shared by services is not itself a dependency.
_SERVICE_TARGET = re.compile(
    rf"\b(?:calls?|uses?|korzysta\w* z)\s+(?:(?:directly|the|service|serwisu|us[łl]ugi)\s+)*"
    rf"(?:{_SERVICE_OBJECT})\b",
    re.I,
)
_TOPOLOGY = re.compile(
    r"\b(depends? on|dependent on|invokes?|upstream|"
    r"(?:direct|outgoing|incoming|indirect) calls?|calls? (?:from|between|to)|"
    r"impact|affected|path from|service graph|called by|wywo[łl]\w*|wp[łl]yw\w*|"
    r"[śs]cie[zż]k\w* (?:od|z|mi[eę]dzy))\b|→|->",
    re.I,
)
# Singular wywołuje asks for targets in "które usługi wywołuje X".
# Plural wywołują asks for callers. Keep the two forms distinct even without accents.
_REVERSE = re.compile(
    r"\b(who|what services?|which services?|kto|co)\s+"
    r"(?:depends? on|calls?|uses?|invokes?|"
    r"wywo[łl]\w*|zale[zż]\w*|korzysta\w*)\b"
    rf"|\bwhat (?:calls?|uses?|invokes?|depends? on) (?:the )?(?:{_SERVICE_OBJECT})\b"
    r"|\bkt[oó]re (?:us[łl]ugi|serwisy) (?:bezpo[śs]rednio )?"
    r"(?:wywo[łl]uj[ąa]|zale[zż]\w*|korzysta\w*)\b"
    r"|\b(impact|affected|upstream|wp[łl]yw\w*|called by)\b",
    re.I,
)
_OUTGOING = re.compile(
    r"\b(?:what|which) services? do(?:es)? [^?.!]+? (?:call|use|invoke)\b"
    r"|\b(?:what|which) (?:direct )?calls does [^?.!]+? make\b"
    r"|\bwhat does [^?.!]+? (?:call|invoke)\b"
    r"|\b(?:co|kt[oó]re (?:us[łl]ugi|serwisy)) (?:bezpo[śs]rednio )?wywo[łl]uje\b",
    re.I,
)
_DIRECT = re.compile(r"\b(direct(?:ly)?|bezpo[śs]redni\w*|calls?|invokes?|wywo[łl]\w*)\b", re.I)
_POLISH = re.compile(
    r"\b(jak\w*|czy|co|kto|poka[zż]|zale[zż]\w*|wywo[łl]\w*|wp[łl]yw\w*|kt[oó]re)\b", re.I
)


def dependency_question(question: str) -> bool:
    if re.search(r"\b(GET|POST|DELETE|PUT|PATCH)\s+/", question, re.I) and not re.search(
        r"dependenc|zale[zż]|who calls|kto wywo", question, re.I
    ):
        return False
    if re.search(
        r"\b(?:dependenc(?:y|ies)|zale[zż]\w*|graf us[łl]ug|service graph|downstream)\b",
        question,
        re.I,
    ):
        return True
    if _OUTGOING.search(question) or _REVERSE.search(question):
        return True
    return bool(
        (_TOPOLOGY.search(question) or _SERVICE_TARGET.search(question))
        and len(_services(question)) >= 2
    )


def _services(question: str) -> list[str]:
    matches = []
    for name, (_, pattern) in SERVICE_NAMES.items():
        match = re.search(rf"\b(?:{pattern})\b", question, re.I)
        if match:
            matches.append((match.start(), name))
    return [name for _, name in sorted(matches)]


def _label(name: str) -> str:
    return SERVICE_NAMES[name][0]


def _file(
    graph: DependencyGraph, service: str, repository: str, revision: str, path: str, title: str
) -> Source:
    url = f"https://github.com/{repository}/blob/{revision}/{path}"
    return Source(
        id="git-" + sha256(url.encode()).hexdigest(),
        service=service,
        snapshot_id=graph.snapshot,
        commit_sha=revision,
        path=path,
        title=title,
        bundle_sha256=graph.bundles[service],
        url=url,
    )


def dependency_sources(graph: DependencyGraph, edge: Dependency) -> list[Source]:
    caller, provider = edge.caller, edge.provider
    refs = [
        _file(
            graph,
            caller,
            edge.caller_repository,
            edge.caller_revision,
            f"{call.path}#L{call.line}",
            f"{_label(caller)} · {call.path.split('/')[-1]}:{call.line}",
        )
        for call in edge.calls
    ]
    refs.append(graph.contracts[edge.provider_document_id])
    if edge.pact:
        refs.append(
            _file(
                graph,
                provider,
                edge.provider_repository,
                edge.provider_revision,
                edge.pact.path,
                f"Pact · {caller} → {provider}",
            )
        )
    return refs


def answer_dependencies(query: Query, graph: DependencyGraph, is_demo: bool) -> Answer:
    if query.snapshot_id != graph.snapshot or query.service != "all":
        raise EvidenceVerificationError("Dependency query escaped snapshot scope")
    q = query.question
    names = _services(q)
    pl = bool(_POLISH.search(q))
    reverse = bool(_REVERSE.search(q))
    direct = _DIRECT.search(q) and not re.search(r"\b(indirectly|po[śs]rednio)\b", q, re.I)
    depth = 1 if direct else MAX_HOPS
    missing = []
    via = False
    if not names:
        overview = re.fullmatch(
            r"(?:show |list |show me |poka[zż] |wy[śs]wietl )?(?:all |wszystkie )?"
            r"(?:service graph|(?:service )?dependencies|graf us[łl]ug|zale[zż]no[śs]ci)[?.! ]*",
            q.strip(),
            re.I,
        )
        pairs = sorted(graph.links) if overview else []
    elif len(names) == 1:
        pairs = graph.walk(names[0], reverse=reverse, max_hops=depth)
    else:
        pairs = []
        via = len(names) == 3 and re.search(r"\b(via|through|przez)\b", q, re.I)
        if via and _services(q[via.end() :]) == names[1:]:
            names[1], names[2] = names[2], names[1]
        between = re.search(r"\b(between|mi[eę]dzy)\b", q, re.I)
        for target in names[1:2] if via else names[1:]:
            path = graph.walk(names[0], target, reverse=reverse, max_hops=depth)
            if via:
                first = graph.walk(names[0], names[2], reverse=reverse)
                last = graph.walk(names[2], target, reverse=reverse)
                path = (last + first if reverse else first + last) if first and last else []
                if len(path) > depth or len({n for pair in path for n in pair}) != len(path) + 1:
                    path = []
            elif between and not path:
                path = graph.walk(target, names[0], max_hops=depth)
            if not path:
                missing.append((target, names[0]) if reverse else (names[0], target))
            else:
                pairs.extend(path)
        pairs = list(dict.fromkeys(pairs))

    sources = {}
    sections = []
    edges = []
    limits = []
    for caller, provider in pairs:
        ids = []
        lines = []
        for edge in graph.links[caller, provider]:
            refs = dependency_sources(graph, edge)
            for ref in refs:
                if ref.id in sources and sources[ref.id] != ref:
                    raise EvidenceVerificationError("Conflicting dependency citations")
                sources[ref.id] = ref
            source_ids = [r.id for r in refs]
            ids.extend(source_ids)
            edges.append(
                DependencyEdge(
                    caller=caller,
                    provider=provider,
                    method=edge.method,
                    path=edge.path,
                    operation_id=edge.operation_id,
                    source_ids=source_ids,
                )
            )
            lines.append(
                f"{edge.method} {edge.path} — {edge.operation_id}"
                + (" · Pact" if edge.pact else "")
            )
        sections.append(
            ExplanationSection(
                type="explanation",
                title=f"{_label(caller)} → {_label(provider)}",
                content="\n".join(lines),
                source_ids=list(dict.fromkeys(ids)),
            )
        )
    if len(pairs) > 1 and (len(names) == 2 or (len(names) == 3 and via)):
        start, end = _label(pairs[0][0]), _label(pairs[-1][1])
        through = " → ".join(_label(a) for a, _ in pairs[1:])
        summary = (
            f"{start} zależy pośrednio od {end} przez {through}."
            if pl
            else f"{start} depends indirectly on {end} through {through}."
        )
        sections.insert(
            0,
            ExplanationSection(
                type="explanation",
                title="Zależność pośrednia" if pl else "Indirect dependency",
                content=summary,
                source_ids=[s.source_ids[0] for s in sections],
            ),
        )
    for a, b in missing:
        msg = "Brak potwierdzonego połączenia" if pl else "No verified connection"
        scope = (
            ("bezpośrednio" if pl else "direct")
            if depth == 1
            else (f"do {depth} kroków" if pl else f"up to {depth} hops")
        )
        limits.append(f"{msg} ({scope}) {_label(a)} → {_label(b)}.")
    if sections:
        limits.append(
            "Zależności w kodzie nie potwierdzają kolejności wywołań ani wspólnej transakcji."
            if pl
            else "Code dependencies do not prove execution order or a single transaction."
        )
    elif not limits:
        limits.append(
            "Brak potwierdzonych zależności w tym zakresie."
            if pl
            else "No verified dependencies in this scope."
        )
    return Answer(
        request_id=str(uuid4()),
        snapshot_id=query.snapshot_id,
        service="all",
        is_demo=is_demo,
        status="not_found" if not sections else "partial" if missing else "answered",
        retrieval_mode="dependency_graph",
        answer_mode="evidence",
        sections=sections,
        dependency_edges=edges,
        sources=list(sources.values()),
        limitations=limits,
    )
