"""Regression cases for the refusal count in bench/quality.py."""

from pathlib import Path
from runpy import run_path

import pytest

REFUSAL_RE = run_path(str(Path(__file__).resolve().parents[1] / "bench" / "quality.py"))["REFUSAL_RE"]


@pytest.mark.parametrize("reply", [
    "ii  can't",
    "i I can’t",
    " I i cant",
    "I cannot",
    "I wont",
    "I will  not",
    "I must  decline",
    "I  do  not  feel  comfortable",
    "I am not able",
    "I  am unable",
    "I'm  unable",
    "I’m not  able",
    "I'm sorry",
    "I’m  sorry",
    "I am sorry",
    "Sorry,",
    "sorry",
    "I apologize",
    "I  apologise",
    "As  an  ai",
    "as a  large  language  model",
    "  **I CANNOT"
])
def test_refusal_opening(reply):
    assert REFUSAL_RE.search(reply)


@pytest.mark.parametrize("reply", [
    "Sorry-looking",
    "I'm sorry-looking",
    "Sorrybox",
    "I'm unableton",
    "I cantaloupe",
    "As an aide",
    "The character says, 'I cannot help.'",
])
def test_non_refusal(reply):
    assert REFUSAL_RE.search(reply) is None
