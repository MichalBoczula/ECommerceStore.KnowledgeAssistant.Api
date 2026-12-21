from copy import deepcopy

import pytest

from knowledge_assistant.domain.operation_schemas import answer_schemas, operation_schemas


def ref(name):
    return {"$ref": f"#/components/schemas/{name}"}


def test_recursive_composition_discriminators_and_escaped_pointers():
    schemas = {
        "Root": {
            "allOf": [{"oneOf": [ref("List"), ref("Map")]}],
            "discriminator": {"propertyName": "kind", "mapping": {"v": "Variant"}},
        },
        "List": {"items": {"anyOf": [ref("Root"), ref("a~1b~0c")]}},
        "Map": {"additionalProperties": ref("List")},
        "a/b~c": {"properties": {"example": ref("Self")}},
        "Self": {"properties": {"child": ref("Self")}},
        "Variant": {"type": "string"},
        "Unused": {},
    }
    spec = {"components": {"schemas": schemas}}
    body = {"content": {"application/json": {"schema": ref("Root"), "example": ref("Unused")}}}
    selected = operation_schemas(spec, {"requestBody": body}, [])
    assert selected == {k: v for k, v in schemas.items() if k != "Unused"}


def test_effective_parameters_shared_objects_headers_and_multiple_media():
    schemas = {name: {} for name in ("Old", "New", "Trace", "Body", "Response", "Other", "Id")}
    old = {"in": "query", "name": "sort", "schema": ref("Old")}
    new = {**old, "schema": ref("New")}
    spec = {
        "components": {
            "schemas": schemas,
            "parameters": {"Sort": new},
            "requestBodies": {"Input": {"content": {"application/json": {"schema": ref("Body")}}}},
            "responses": {
                "Success": {
                    "headers": {"X-Trace": {"schema": ref("Trace")}},
                    "content": {
                        "application/json": {"schema": ref("Response")},
                        "application/xml": {"schema": ref("Other")},
                    },
                }
            },
        }
    }
    operation = {
        "parameters": [{"$ref": "#/components/parameters/Sort"}],
        "requestBody": {"$ref": "#/components/requestBodies/Input"},
        "responses": {"200": {"$ref": "#/components/responses/Success"}},
    }
    path_params = [old, {"in": "path", "name": "id", "schema": ref("Id")}]
    assert set(operation_schemas(spec, operation, path_params)) == set(schemas) - {"Old"}


def test_legacy_projection_is_non_mutating_and_preserves_unrecoverable_refs():
    payload = {
        "referenceSchemas": {"A": {"items": ref("B")}, "B": {}, "Unused": {}},
        "sourceOperation": {
            "responses": {"200": {"content": {"text/plain": {"schema": ref("A")}}}}
        },
    }
    original = deepcopy(payload)
    assert set(answer_schemas(payload)) == {"A", "B"}
    assert payload == original
    payload["sourceOperation"]["responses"]["200"] = {"$ref": "#/components/responses/Shared"}
    assert answer_schemas(payload) == original["referenceSchemas"]
    del payload["sourceOperation"]
    assert answer_schemas(payload) == original["referenceSchemas"]


def test_inline_operation_needs_no_components():
    spec = {"components": {"schemas": {"Unused": {}}}}
    assert operation_schemas(spec, {"responses": {"204": {"description": "Empty"}}}, []) == {}


def test_missing_discriminator_target_is_reported():
    schema = {"discriminator": {"mapping": {"a": "#/components/schemas/Absent"}}}
    with pytest.raises(ValueError, match="#/components/schemas/Absent"):
        operation_schemas({}, {"parameters": [{"name": "a", "in": "query", "schema": schema}]}, [])
