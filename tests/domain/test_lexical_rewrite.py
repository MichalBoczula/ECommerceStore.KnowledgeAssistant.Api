import pytest

from knowledge_assistant.domain.semantic.rewrite import MAX_EXTRA_TERMS, lexical_query


@pytest.mark.parametrize(
    "service,question,terms",
    [
        ("products", "Czy procesor graficzny jest wymagany?", {"GPU"}),
        ("products", "Is a graphics processor required?", {"GPU"}),
        ("products", "Can I omit the processor and graphics processor?", {"CPU", "GPU"}),
        ("products", "Can a handset cost nothing?", {"price", "zero"}),
        ("invoices", "Czy ilość w koszyku może wynosić -1?", {"quantity", "shopping", "cart"}),
        ("users", "Czy NIP firmy może się powtarzać?", {"company", "tax", "ID"}),
        ("payments", "Co zwróci webhook bez podpisu?", {"Stripe", "signature"}),
    ],
)
def test_terms_are_additive_and_scoped(service, question, terms):
    text = lexical_query(question, service)
    assert text.startswith(question + " ")
    assert set(text[len(question) :].split()) == terms


@pytest.mark.parametrize(
    "question",
    [
        "GET /mobile-phones?price=0",
        "phone price zero can save it?",
        "Czy przy zapisie telefonu można pominąć CPU lub GPU?",
        "procesor " + "x" * 3990,
    ],
)
def test_paths_specific_fields_and_full_questions_stay_intact(question):
    assert lexical_query(question, "products") == question


def test_rewrite_never_combines_service_dictionaries():
    question = "Jak obsłużyć brak podpisu w Payments i NIP firmy w Users?"
    assert lexical_query(question, "payments") == question + " Stripe signature"
    assert lexical_query(question, "users") == question + " tax ID company"
    assert lexical_query(question, "all") == question


def test_rewrite_limits_distinct_terms():
    q = "procesor procesor graficzny cena filtr wersje sortowanie historia nieaktywny"
    extra = lexical_query(q, "products")[len(q) :].split()
    assert len(set(extra)) == len(extra) == MAX_EXTRA_TERMS


def test_specific_tax_term_is_not_diluted_by_generic_payment_terms():
    q = "Jak VAT zmienia kwotę płatności?"
    assert lexical_query(q, "payments") == q
