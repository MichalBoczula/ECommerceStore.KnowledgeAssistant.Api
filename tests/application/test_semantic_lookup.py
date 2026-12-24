import pytest

from knowledge_assistant.application.services.evidence_catalog import lookup_contracts


@pytest.fixture
def contracts(demo):
    template = next(d for d in demo.corpus.documents if d.kind == "api_contract")

    def operation(service, name, method, path):
        d = template.model_copy(deep=True)
        d.source.service = service
        d.operation_id = d.id = d.source.id = name
        d.payload.update(operationId=name, responsibility=name, method=method, path=path)
        return d

    return [
        operation("products", "CreateMobilePhone", "POST", "/mobile-phones"),
        operation("products", "FilterMobilePhones", "POST", "/mobile-phones/filter"),
        operation("products", "GetMobilePhone", "GET", "/mobile-phones/{id}"),
        operation("products", "UpdateMobilePhone", "PUT", "/mobile-phones/{id}"),
        operation("users", "CreateCustomer", "POST", "/customers"),
        operation("invoices", "CreateShoppingCart", "POST", "/shopping-carts/{clientId}"),
        operation("payments", "CreateCheckoutSession", "POST", "/checkout-sessions"),
    ]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How can i add new mobile phone?", "CreateMobilePhone"),
        ("How do I add a new handset?", "CreateMobilePhone"),
        ("Jak mogę dodać nowy telefon?", "CreateMobilePhone"),
        ("how can i to get a mobile phone", "GetMobilePhone"),
        ("how to get mobile phone", "GetMobilePhone"),
        ("How do I look up a cell phone?", "GetMobilePhone"),
        ("Zmień smartfon", "UpdateMobilePhone"),
        ("modify handset", "UpdateMobilePhone"),
        ("Create client", "CreateCustomer"),
        ("Utwórz koszyk", "CreateShoppingCart"),
        ("Utwórz sesję Stripe", "CreateCheckoutSession"),
        ("GET /mobile-phones/{id}", "GetMobilePhone"),
    ],
)
def test_scoped_lookup_uses_documented_operations(contracts, question, expected):
    assert [doc.operation_id for doc in lookup_contracts(question, contracts)] == [expected]


@pytest.mark.parametrize(
    "question",
    [
        "save phone",
        "new phone",
        "add handset to favorites",
        "how to add a handset and pay",
        "get a handset by serial number",
        "show tests for adding a mobile phone",
        "how to disable a handset",
        "how to get headphones",
    ],
)
def test_ambiguous_or_qualified_queries_do_not_invent_contracts(contracts, question):
    assert not lookup_contracts(question, contracts)


def test_absent_service_does_not_authorize_an_alias(contracts):
    assert not lookup_contracts("create handset", contracts[4:])


def test_aliases_do_not_replace_a_qualified_request_with_a_broader_operation(contracts):
    assert not lookup_contracts("get mobile phone history", contracts)
    assert not lookup_contracts("get phone by order id", contracts)


def test_dictionary_only_expands_aliases_in_the_owning_service(contracts):
    other = contracts[0].model_copy(deep=True)
    other.source.service = "users"
    assert lookup_contracts("insert smartphone", [other]) == []
    assert lookup_contracts("insert smartphone", [other, *contracts]) == [contracts[0]]
