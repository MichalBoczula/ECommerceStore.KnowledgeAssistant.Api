import pytest

from knowledge_assistant.domain.semantic.normalization import correction_index, normalize_question


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hey, please how can i to get a mobile phnoe?", "how to get a mobile phone?"),
        ("How I can moidify a moblie phone?", "how to modify a mobile phone?"),
        ("Prosze, jak moge dodac nowy telefon?", "jak mogę dodać nowy telefon?"),
        ("czy możesz usun fakture", "usuń fakturę"),
        ("Please show the responce", "show the response"),
        ("Jak wyswietl platnosci?", "Jak wyświetl płatności?"),
        ("do not deltee AB-03", "do not delete AB-03"),
        ("GET /phnoe/{id}?amount=0 show responce", "GET /phnoe/{id}?amount=0 show response"),
        ("Users and Paymetns for AB-03", "Users and Payments for AB-03"),
    ],
)
def test_language_variants(raw, expected):
    assert normalize_question(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "GET /moblie-phones/{phnoe:guid}?phnoe=phnoe",
        "AB-03 PaymetnsId PHNOE X-phnoe-12 phnoe_id",
        "Nie zmieniaj kwoty -10.50 dla orderId=AB-03",
        "What if amount is zero and status is not Paid?",
        "Check \"moblie phnoe\" and `creat` and 'moidify'",
        "To zadanie dotyczy faktury",
        'POST /payments {"status":"phnoe"}',
        "Email phnoe@example.test or https://example.test/creat",
        "How do I get an invoice by order ID?",
    ],
)
def test_constraints_survive(text):
    assert normalize_question(text) == text


def test_known_words_and_ambiguous_edits_are_never_overwritten():
    assert "abcde" not in correction_index({"bacde", "abdce"})
    assert "abcde" not in correction_index({"abcde", "bacde"})
