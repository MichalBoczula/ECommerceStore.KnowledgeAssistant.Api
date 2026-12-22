"""Directed reachability over a single reviewed corpus, independent of execution time."""

from collections import defaultdict, deque

from .dependencies import Dependency
from .errors import EvidenceVerificationError
from .models import Corpus

MAX_HOPS = 3
Pair = tuple[str, str]


class DependencyGraph:
    def __init__(self, corpus: Corpus):
        self.snapshot = corpus.snapshot_id
        self.links: dict[Pair, list[Dependency]] = defaultdict(list)
        self.contracts = {}
        self.bundles = {}
        self.forward = defaultdict(set)
        self.reverse = defaultdict(set)
        revisions = defaultdict(set)
        routes = defaultdict(list)
        for doc in corpus.documents:
            src = doc.source
            if src.snapshot_id != self.snapshot:
                raise EvidenceVerificationError("Mixed dependency snapshots")
            repo = doc.payload.get("provenance", {}).get("repository")
            revisions[src.service].add((repo, src.commit_sha, src.bundle_sha256))
            self.bundles[src.service] = src.bundle_sha256
            if doc.kind == "api_contract":
                routes[src.service, doc.payload.get("method"), doc.payload.get("path")].append(doc)

        seen = set()
        for edge in corpus.dependencies:
            key = (edge.provider, edge.method, edge.path)
            if (
                edge.snapshot_id != self.snapshot
                or edge.caller == edge.provider
                or (edge.caller, key) in seen
                or len(routes[key]) != 1
                or (edge.pact and edge.pact.consumer_revision != edge.caller_revision)
            ):
                raise EvidenceVerificationError("Invalid dependency scope or ambiguous binding")
            seen.add((edge.caller, key))
            for service, repo, revision in (
                (edge.caller, edge.caller_repository, edge.caller_revision),
                (edge.provider, edge.provider_repository, edge.provider_revision),
            ):
                if revisions[service] != {(repo, revision, self.bundles.get(service))}:
                    raise EvidenceVerificationError("Dependency revision differs from snapshot")
            doc = routes[key][0]
            if (
                doc.id != edge.provider_document_id
                or doc.source.id != edge.provider_source_id
                or doc.operation_id != edge.operation_id
            ):
                raise EvidenceVerificationError("Dependency operation differs from cited contract")
            self.contracts[doc.id] = doc.source
            self.links[edge.caller, edge.provider].append(edge)
            self.forward[edge.caller].add(edge.provider)
            self.reverse[edge.provider].add(edge.caller)

    def walk(
        self,
        start: str,
        target: str | None = None,
        *,
        reverse: bool = False,
        max_hops: int = MAX_HOPS,
    ) -> list[Pair]:
        """One shortest path to a target, or all bounded links from the start.

        Reverse lookup follows providers to callers but always returns the original arrows.
        """
        if not 1 <= max_hops <= MAX_HOPS:
            raise ValueError("Invalid dependency depth")
        neighbors = self.reverse if reverse else self.forward
        queue = deque([(start, [])])
        visited = {start}
        result = []
        while queue:
            node, path = queue.popleft()
            if len(path) >= max_hops:
                continue
            for other in sorted(neighbors.get(node, ())):
                pair = (other, node) if reverse else (node, other)
                result.append(pair)
                if other in visited:
                    continue
                visited.add(other)
                branch = [pair, *path] if reverse else [*path, pair]
                if other == target:
                    return branch
                queue.append((other, branch))
        return result if target is None else []
