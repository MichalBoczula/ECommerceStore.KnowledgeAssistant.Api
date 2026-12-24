import pytest

from knowledge_assistant.domain.semantic import Concept, dictionary


@pytest.mark.parametrize(
    ("phrase", "name", "service"),
    [
        ("  MOBILE-phones ", "mobile_phone", "products"),
        ("telefon komórkowy", "mobile_phone", "products"),
        ("profil klienta", "customer", "users"),
        ("koszyk", "shopping_cart", "invoices"),
        ("fakturę", "invoice", "invoices"),
        ("sesja Stripe", "checkout_session", "payments"),
        ("płatnos\u0301c\u0301", "payment", "payments"),
    ],
)
def test_entity_aliases(phrase, name, service):
    assert dictionary.lookup("entity", phrase) == {Concept("entity", name, service)}


@pytest.mark.parametrize(
    ("phrase", "meanings"),
    [
        ("ZAPISZ", {"create", "update"}),
        ("save", {"create", "update"}),
        ("pobierz", {"download", "read"}),
        ("modify", {"update"}),
        ("wyłącz", {"deactivate"}),
        ("new", set()),
        ("forget", set()),
        ("orderId", set()),
    ],
)
def test_actions_keep_ties_and_respect_boundaries(phrase, meanings):
    assert {m.name for m in dictionary.lookup("action", phrase)} == meanings


def test_scan_preserves_order_and_prefers_specific_phrases():
    matches = dictionary.scan(
        "entity", "Compare top mobile phones, phone history and payment status"
    )
    assert matches == (
        {Concept("entity", "top_phones", "products")},
        {Concept("entity", "mobile_phone_history", "products")},
        {Concept("entity", "payment_status", "payments")},
    )
    assert dictionary.scan("entity", "headphones and preorders") == ()


def test_answer_topics_are_independent_from_operations():
    question = "create mobile phone, validation, contract (response, request)"
    assert dictionary.scan("action", question) == ({Concept("action", "create")},)
    assert dictionary.scan("intent", question) == tuple(
        {Concept("intent", name)} for name in ("validation", "contract", "response", "request")
    )
    assert dictionary.scan("intent", "Reguły walidacji i wyniki testów") == (
        {Concept("intent", "validation")},
        {Concept("intent", "executions")},
    )


def test_action_prefix_is_derived_from_config_and_preserves_qualifiers():
    assert dictionary.action_prefix("look up the handset by ID") == (
        {Concept("action", "read")},
        "the handset by ID",
    )
    assert dictionary.action_prefix("pokaż wszystkie telefony") == (
        {Concept("action", "list")},
        "telefony",
    )
