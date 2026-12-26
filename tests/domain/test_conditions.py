import pytest

from knowledge_assistant.domain.semantic.conditions import interpret, matches


@pytest.mark.parametrize(
    "question,positive,negative",
    [
        ("What if amount is zero?", "amount 0.", "amount 0.25"),
        ("Co jeśli kwota wynosi 0?", "amount = 0.00", "amount 10"),
        ("What if amount < 0?", "amount -1", "amount 0"),
        ("amount at most 0", "amount -0.5", "amount 0.001"),
        ("ilość <= 0", "quantity is 0", "amount 0"),
        ("cena powyżej 1,25", "price 1.26", "price 1.25"),
        ("price >= 0.5", "price 0,50", "price 0.499"),
        ("What if price is negative?", "price -10", "price 0"),
        ("amount = 0", '"amount": 0', "not amount 0"),
        (
            "registration individual=null",
            "Reject a null Individual",
            "null individual billing address",
        ),
        ("companies is omitted", 'companies representation is "omitted"', "null companies"),
        ("companies: null", "Accept null companies", "empty companies"),
        ("missing signature", "Reject a missing signature", "Reject an invalid signature"),
        ("błędny podpis", "Invalid signature", "Reject a missing signature"),
        ("duplikat powiadomienia", "Concurrent duplicate delivery", "Duplicate JSON keys"),
        ("Firma ze zduplikowanym NIP", "duplicate company tax ID", "invalid tax ID"),
        ("zamówienie innego klienta", "Another client's order", "a cancelled order"),
        ("Faktura bez pliku", "missing Blob PDF", "missing invoice"),
        ("ponowne usunięcie telefonu", "Repeating a soft delete", "Delete an unknown phone"),
        ("Aktualizacja bez zmian", "unchanged phone details", "Save changes"),
        ("duplicate invoice", "invoice already exists", "invoice generation in progress"),
        ("generation locked", "active invoice reservation", "expired invoice reservation"),
    ],
)
def test_condition_matches_bound_evidence_only(demo, question, positive, negative):
    condition = interpret(question)
    assert condition
    doc = demo.corpus.documents[0].model_copy(
        update={
            "kind": "scenario",
            "title": "Test",
            "content": positive,
            "payload": {"steps": [{"text": positive}]},
        }
    )
    assert matches(condition, doc)
    doc.payload["steps"] = [{"text": negative}]
    assert not matches(condition, doc)


@pytest.mark.parametrize(
    "question",
    [
        "amount is not zero",
        "amount != 0",
        "amount 0 or -1",
        "companies omitted vs null",
        "quantity = 0 and price = 1",
        "amount is 1234567890123456789012345",
        "price = 0.1234567890123",
        "amount 1e5",
        "totalAmount=0",
        "no matching field",
        "x" * 801 + " amount is zero",
    ],
)
def test_unsupported_or_multiple_conditions_abstain(question):
    assert interpret(question) is None


def test_execution_metadata_is_not_business_evidence(demo):
    condition = interpret("amount < 0")
    doc = demo.corpus.documents[0].model_copy(
        update={
            "kind": "execution",
            "title": "test",
            "content": "amount -1",
            "payload": {"status": "failed", "attachments": [{"name": "amount -1"}]},
        }
    )
    assert not matches(condition, doc)
    doc.payload["steps"] = [{"name": "when amount is -1"}]
    assert matches(condition, doc)


@pytest.mark.parametrize(
    "question", ["Co jeśli brakuje podpisu?", "Webhook bez podpisu", "Missing Stripe signature"]
)
def test_missing_signature_is_not_an_invalid_one(question):
    assert interpret(question) == interpret("missing signature")
    assert interpret(question) != interpret("What if the signature is invalid?")


def test_one_condition_with_two_possible_effects():
    assert interpret("Does a duplicate event change history or run the worker?") == interpret(
        "duplicate event"
    )
    assert interpret("Duplicate event or invalid signature?") is None
