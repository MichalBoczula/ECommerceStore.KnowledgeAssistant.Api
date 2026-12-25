import pytest

from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.domain.semantic.rewrite import lexical_query
from knowledge_assistant.domain.semantic.topics import topic_key


@pytest.mark.parametrize(
    "service,question,action,entity",
    [
        ("products", "Which reivsions share a timestamp?", "read", "mobile_phone_history"),
        ("products", "Co ustala kolejność wersji telefonu?", "read", "mobile_phone_history"),
        ("products", "Jak działa ranking telefonów?", "list", "top_phones"),
        ("products", "What sets the catalog listing order?", "list", "mobile_phone"),
        ("products", "How is a free phone added at creation?", "create", "mobile_phone"),
        ("products", "Czy filtr ceny dopuści ujemny próg?", "search", "mobile_phone"),
        ("products", "Czy odczyt po ID zwróci nieaktywny telefon?", "read", "mobile_phone"),
        ("products", "Do inactive handsets appear in a batch?", "batch", "mobile_phone"),
        ("products", "Repeat delete for an inactive phone?", "delete", "mobile_phone"),
        ("products", "What if I update a phone without edits?", "update", "mobile_phone"),
        ("payments", "How does VAT affect the order total?", "create", "checkout_session"),
        ("payments", "Które pole przekierowuje do Stripe?", "create", "checkout_session"),
        ("payments", "Czy powrót ze Stripe zmienia stan płatności?", "receive", "webhook"),
        ("payments", "Stripe Checkout webhook destination?", "receive", "webhook"),
        ("payments", "What if a Stripe session expires?", "receive", "webhook"),
        ("payments", "Which Stripe session reservation is eligible?", "create", "checkout_session"),
        ("payments", "How do I use baseline Pay with VAT?", "pay", "payment"),
    ],
)
def test_business_roles(service, question, action, entity):
    verb, concept = topic_key(normalize_question(question), service)
    assert (verb, concept.service, concept.name) == (action, service, entity)


@pytest.mark.parametrize(
    "service,question",
    [
        ("products", "Is amount zero valid?"),
        ("products", "Can I save a phone at this price?"),
        ("products", "How do I delete an account?"),
        ("products", "Top phones and phone revisions"),
        ("products", "GET /mobile-phones/top vs revisions"),
        ("payments", "VAT"),
        ("payments", "What is the payment status?"),
        ("payments", "Direct pay and hosted checkout"),
        ("payments", "Invoice failure after Paid"),
        ("payments", "Compare webhook vs checkout"),
        ("payments", "phone revisions"),
        ("all", "Stripe session reservation"),
        ("users", "delete phone"),
    ],
)
def test_no_domain_shortcut(service, question):
    assert topic_key(question, service) is None


def test_recovery_and_order_status_have_separate_search_terms():
    recovery = "Jak wznowić realizację po błędzie faktury?"
    assert "invoice fulfillment retry recovery" in lexical_query(recovery, "payments")
    assert "fulfillment" not in lexical_query(recovery, "products")
    order = "Jaki stan zamówienia umożliwia rezerwację sesji Stripe?"
    assert "order status checkout eligibility" in lexical_query(order, "payments")
    assert "eligibility" not in lexical_query("Stan płatności dla sesji Stripe", "payments")
