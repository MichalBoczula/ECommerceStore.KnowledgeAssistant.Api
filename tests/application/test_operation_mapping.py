import pytest

from knowledge_assistant.application.services.evidence_catalog import operation_key
from knowledge_assistant.domain.semantic.operations import OperationMap


@pytest.fixture
def contract(demo):
    template = next(d for d in demo.corpus.documents if d.kind == "api_contract")

    def make(service, name, method, path, summary=""):
        doc = template.model_copy(deep=True)
        doc.id = doc.source.id = f"{service}-{name}"
        doc.source.service = service
        doc.operation_id = name
        doc.payload.update(method=method, path=path, operationId=name, responsibility=summary)
        return doc

    return make


@pytest.mark.parametrize(
    "service,name,method,path,question",
    [
        ("products", "GetMobilePhoneById", "GET", "/mobile-phones/{id}", "get handset"),
        ("products", "GetMobilePhones", "GET", "/mobile-phones", "browse phones"),
        (
            "products",
            "GetMobilePhoneHistory",
            "GET",
            "/mobile-phones/{id}/history",
            "get handset revisions",
        ),
        ("products", "GetFiltered MobilePhones", "POST", "/mobile-phones/filter", "filter devices"),
        ("products", "GetTopMobilePhones", "GET", "/mobile-phones/top", "list top phones"),
        ("users", "UpdateIndividualData", "PATCH", "/customers/{id}", "modify client"),
        ("users", "AddCompany", "POST", "/companies", "Dodaj firmę"),
        (
            "payments",
            "createOrderCheckout",
            "POST",
            "/orders/{id}/checkout",
            "create stripe session",
        ),
        ("payments", "getPaymentByOrderId", "GET", "/payments/{orderId}", "fetch payment"),
        ("invoices", "CreateClientDataVersion", "POST", "/profiles", "create billing profile"),
        ("invoices", "CreateInvoiceForOrder", "POST", "/orders/{id}/invoice", "create invoice"),
        ("invoices", "DownloadInvoicePdf", "GET", "/invoices/{id}/pdf", "download invoice PDF"),
    ],
)
def test_snapshot_bound_aliases(demo, contract, service, name, method, path, question):
    doc = contract(service, name, method, path)
    mapping = OperationMap(demo.corpus.model_copy(update={"documents": [doc]}))
    key = operation_key(question)
    assert mapping.candidates(key, "all") == mapping.candidates(key, service) == (doc,)
    assert mapping.candidates(key, "other") == ()


def test_collisions_and_unknown_operations_are_visible(demo, contract):
    first = contract("products", "GetMobilePhoneById", "GET", "/phones/{id}")
    second = contract("products", "GetMobilePhoneByCode", "GET", "/phones/{code}")
    unknown = contract("products", "Process", "POST", "/phones")
    wrong = contract("users", "GetMobilePhoneById", "GET", "/phones/{id}")
    stale = contract("products", "GetMobilePhoneByName", "GET", "/phones/{name}")
    stale.source.snapshot_id = "old"
    docs = [first, second, unknown, wrong, stale]

    def build(docs):
        return OperationMap(demo.corpus.model_copy(update={"documents": docs}))

    mapping = build(docs)
    assert mapping.candidates(operation_key("get handset"), "products") == (second, first)
    assert mapping.report() == build(docs[::-1]).report()
    assert {row["sourceId"]: row["status"] for row in mapping.report()["operations"]} == {
        first.id: "ambiguous",
        second.id: "ambiguous",
        unknown.id: "unmapped",
        wrong.id: "unmapped",
    }


def test_missing_operation_id_uses_static_path_and_summary(demo, contract):
    doc = contract("products", "POST /phones", "POST", "/phones", "Create a handset")
    mapping = OperationMap(demo.corpus.model_copy(update={"documents": [doc]}))
    assert mapping.candidates(operation_key("add smartphone"), "all") == (doc,)


@pytest.mark.parametrize(
    "question",
    [
        "save phone",
        "do not create a handset",
        "get phone by order id",
        "create phone and pay",
        "get phone history tests",
        "POST /mobile-phones",
    ],
)
def test_mapping_does_not_drop_constraints(question):
    assert operation_key(question) is None
