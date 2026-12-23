import pytest

from saywhen.eval.wer import errors


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("the cat sat", "The cat sat.", (0, 3)),
        ("the cat sat", "the cat", (1, 3)),  # deletion
        ("the cat sat", "the big cat sat", (1, 3)),  # insertion
        ("the cat sat", "the dog sat", (1, 3)),  # substitution
        ("the cat sat", "", (3, 3)),
        ("", "hello there", (2, 0)),
        ("don't stop", "dont stop", (1, 2)),
    ],
)
def test_errors(reference, hypothesis, expected):
    assert errors(reference, hypothesis) == expected
