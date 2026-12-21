"""Select original component definitions without inlining recursive schemas."""

from urllib.parse import unquote


def pointer_parts(ref: str) -> list[str]:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError(f"External OpenAPI references must be bundled before ingestion: {ref}")
    return [p.replace("~1", "/").replace("~0", "~") for p in unquote(ref[2:]).split("/")]


def pointer_target(root: dict, ref: str):
    value = root
    for part in pointer_parts(ref):
        try:
            if isinstance(value, list) and part.isdecimal():
                value = value[int(part)]
            elif isinstance(value, dict):
                value = value[part]
            else:
                raise KeyError(part)
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"Unresolved OpenAPI reference: {ref}") from exc
    return value


def component_object(value: dict, spec: dict) -> dict:
    """Follow a chain of reusable OpenAPI objects, preserving nested schema refs."""
    seen = set()
    while "$ref" in value:
        ref = value["$ref"]
        if ref in seen:
            raise ValueError(f"Circular OpenAPI object reference: {ref}")
        seen.add(ref)
        target = pointer_target(spec, ref)
        value = {**target, **{k: v for k, v in value.items() if k != "$ref"}}
    return value


def operation_schemas(spec: dict, operation: dict, path_parameters: list) -> dict:
    """Start at the effective parameters, request and every response media type."""
    definitions = spec.get("components", {}).get("schemas", {})
    parameters = {}
    for raw in [*path_parameters, *operation.get("parameters", [])]:
        param = component_object(raw, spec)
        parameters[param.get("in"), param.get("name")] = param
    pending = [*parameters.values(), operation.get("requestBody", {})]
    pending.extend(operation.get("responses", {}).values())
    selected = {}
    visited = set()
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        for key in ("$ref", "$dynamicRef", "$recursiveRef"):
            ref = node.get(key)
            if ref is None or ref == "#" or ref in visited:
                continue
            visited.add(ref)
            parts = pointer_parts(ref)
            target = pointer_target(spec, ref)
            if parts[:2] == ["components", "schemas"] and len(parts) >= 3:
                name = parts[2]
                # A pointer to a sub-schema still requires the complete owner definition.
                if name not in selected:
                    selected[name] = definitions[name]
                    pending.append(selected[name])
            else:
                pending.append(target)
        for key, value in node.items():
            if key in {
                "properties",
                "patternProperties",
                "headers",
                "content",
                "encoding",
                "dependentSchemas",
                "$defs",
                "definitions",
            } and isinstance(value, dict):
                pending.extend(value.values())
            elif key == "discriminator" and isinstance(value, dict):
                for mapped in value.get("mapping", {}).values():
                    if mapped in definitions:
                        mapped = "#/components/schemas/" + mapped.replace("~", "~0").replace(
                            "/", "~1"
                        )
                    pending.append({"$ref": mapped})
            elif key not in {"example", "examples", "default", "enum", "const", "links"}:
                pending.append(value)
    return {name: schema for name, schema in definitions.items() if name in selected}


def answer_schemas(payload: dict) -> dict:
    """Project legacy snapshots on read without changing their indexed content hashes."""
    definitions = payload.get("referenceSchemas", {})
    if not definitions or payload.get("operationScopedSchemas"):
        return definitions
    raw = payload.get("sourceOperation")
    if raw is None:
        return definitions
    # Old snapshots kept expanded path parameters and only the schemas component.
    # Preserve the original dictionary if the raw dependency chain cannot be recovered.
    try:
        return operation_schemas(
            {"components": {"schemas": definitions}}, raw, payload.get("pathParameters", [])
        )
    except ValueError:
        return definitions
