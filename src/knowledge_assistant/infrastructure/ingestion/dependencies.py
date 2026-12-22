"""Join reviewed source bindings to exact provider operations at snapshot import."""

from collections import defaultdict

from pydantic import TypeAdapter

from knowledge_assistant.domain.dependencies import Dependency, OperationBinding
from knowledge_assistant.domain.models import Corpus


def attach_dependencies(corpus: Corpus, catalog: object) -> list[str]:
    bindings = TypeAdapter(list[OperationBinding]).validate_python(catalog)
    revisions = defaultdict(set)
    operations = defaultdict(list)
    for doc in corpus.documents:
        source = doc.source
        if source.snapshot_id != corpus.snapshot_id:
            raise ValueError("Mixed dependency snapshots")
        repo = doc.payload.get("provenance", {}).get("repository")
        revisions[source.service].add((repo, source.commit_sha))
        if doc.kind == "api_contract":
            key = (source.service, doc.payload["method"], doc.payload["path"])
            operations[key].append(doc)

    edges, warnings, seen = [], [], set()
    for binding in bindings:
        key = (binding.provider, binding.method, binding.path)
        identity = (binding.caller, *key)
        label = f"{binding.caller} -> {binding.provider} {binding.method} {binding.path}"
        if binding.caller == binding.provider or identity in seen:
            raise ValueError("Duplicate or self-referencing dependency binding")
        seen.add(identity)
        if revisions[binding.caller] != {
            (binding.caller_repository, binding.caller_revision)
        } or revisions[binding.provider] != {
            (binding.provider_repository, binding.provider_revision)
        }:
            warnings.append(f"{label}: missing service or revision mismatch")
            continue
        candidates = operations[key]
        if len(candidates) != 1 or candidates[0].operation_id != binding.operation_id:
            warnings.append(f"{label}: missing, ambiguous or changed provider operation")
            continue
        doc = candidates[0]
        if binding.pact and binding.pact.consumer_revision != binding.caller_revision:
            warnings.append(f"{label}: excluded Pact from {binding.pact.consumer_revision}")
            binding = binding.model_copy(update={"pact": None})
        edges.append(
            Dependency(
                **binding.model_dump(),
                snapshot_id=corpus.snapshot_id,
                provider_document_id=doc.id,
                provider_source_id=doc.source.id,
            )
        )
    corpus.dependencies = edges
    return warnings
