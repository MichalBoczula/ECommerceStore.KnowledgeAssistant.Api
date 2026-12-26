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


@pytest.mark.parametrize(
    "scope,question,action,entity",
    [
        ("users", "How do I sign up an admin?", "create", "admin"),
        (
            "users",
            "Czy pobranie administratora po ID zewnętrznym zapisuje logowanie?",
            "read",
            "admin",
        ),
        ("users", "Customer creation with a duplicate external ID", "create", "customer"),
        ("users", "Which customer uses this identity provider ID?", "read", "customer"),
        ("users", "Concurrent edits to personal data", "update", "customer"),
        ("users", "Jak dodać firmę z tym samym NIP?", "create", "company"),
        ("users", "How can I edit a customer's company?", "update", "company"),
        ("users", "Show my favourites", "read", "favorite"),
        ("users", "Can I bookmark a product twice?", "create", "favorite"),
        ("users", "Usuń jeden produkt z ulubionych", "delete", "favorite"),
        ("users", "Wyczyść listę ulubionych klienta", "clear", "favorite"),
        ("invoices", "Can I issue an invoice for someone else's order?", "create", "invoice"),
        ("invoices", "Which order state is eligible for an invoice?", "create", "invoice"),
        ("invoices", "Jak pobrać metadane faktury po ID zamówienia?", "by_order", "invoice"),
        ("invoices", "Fetch the invoice by invoiceId", "by_id", "invoice"),
        ("invoices", "Gdzie jest plik PDF faktury?", "download", "invoice_pdf"),
        ("invoices", "Initialize my shopping cart", "create", "shopping_cart"),
        ("invoices", "Show the current basket", "read", "shopping_cart"),
        ("invoices", "Jak zmienić pozycje w koszyku?", "update", "shopping_cart"),
        ("invoices", "What remains in the cart after checkout?", "create", "order"),
        ("invoices", "Pokaż historię zamówień klienta", "by_client", "order"),
        ("invoices", "Get order by order ID", "by_id", "order"),
        ("invoices", "Allowed order status transitions", "update", "order"),
        ("invoices", "Add another client data version", "create", "billing_profile"),
        ("invoices", "Pokaż najnowsze dane do faktury", "read", "billing_profile"),
    ],
)
def test_account_and_invoice_topics(scope, question, action, entity):
    key = topic_key(normalize_question(question), scope)
    assert key and (key[0], key[1].service, key[1].name) == (action, scope, entity)


@pytest.mark.parametrize(
    "scope,question",
    [
        ("users", "Find an external account"),
        ("users", "Attach an external account to a customer"),
        ("users", "Add an address to a customer"),
        ("users", "Show my empty favorites list and remove one or clear it"),
        ("invoices", "Get the billing profile and download the invoice"),
        ("users", "Register a customer and an admin"),
        ("users", "Add or edit a company"),
        ("users", "Add and remove favorites"),
        ("users", "Clear favorites DELETE /favorites"),
        ("users", "Get invoice by order ID"),
        ("invoices", "Show invoice by invoice ID or order ID"),
        ("invoices", "Issue and download the invoice"),
        ("invoices", "Create a cart and issue an invoice"),
        ("invoices", "Compare order history vs order status transitions"),
        ("invoices", "Show my favorites"),
        ("all", "Download invoice PDF"),
    ],
)
def test_account_hints_abstain(scope, question):
    assert topic_key(question, scope) is None


def test_invoice_eligibility_expands_only_invoice_search():
    q = "Which order status allows an invoice?"
    assert "validation policy" in lexical_query(q, "invoices")
    assert "validation policy" not in lexical_query(q, "payments")
    assert "validation policy" not in lexical_query("Order status changes", "invoices")
