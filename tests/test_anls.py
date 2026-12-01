"""ANLS scoring for DocVQA / InfographicVQA (src/merger/mixed.py::anls, imported by the paper scripts 58, 72, 76, 82, 84)."""

import pytest

from merger.mixed import anls, lev


@pytest.mark.parametrize(
    "a,b,d",
    [("", "", 0), ("abc", "", 3), ("kitten", "sitting", 3), ("flaw", "lawn", 2), ("same", "same", 0)],
)
def test_levenshtein(a: str, b: str, d: int) -> None:
    assert lev(a, b) == d
    assert lev(b, a) == d


def test_exact_match_is_one() -> None:
    assert anls("1,234 dollars", ["1,234 dollars"]) == 1.0


def test_case_and_whitespace_are_normalised() -> None:
    assert anls("  New   York ", ["new york"]) == 1.0


def test_one_character_edit_on_long_answer() -> None:
    # 20 characters, one substitution: NL = 1 / 20
    assert anls("international bank X", ["international bank Y"]) == pytest.approx(0.95)
    # one deletion on a 10-character answer: NL = 1 / 10
    assert anls("abcdefghi", ["abcdefghij"]) == pytest.approx(0.9)


def test_distance_at_or_above_threshold_scores_zero() -> None:
    assert anls("xyz", ["abc"]) == 0.0  # NL = 1
    assert anls("ab", ["ax"]) == 0.0  # NL = 0.5 exactly: not below tau
    assert anls("abcd", ["abxy"]) == 0.0  # NL = 0.5
    assert anls("abcde", ["abcxy"]) == pytest.approx(0.6)  # NL = 0.4 < 0.5


def test_best_over_multiple_references() -> None:
    assert anls("cat", ["dog", "cat"]) == 1.0
    assert anls("colour", ["color", "hue"]) == pytest.approx(1 - 1 / 6)
    assert anls("nothing", ["a", "b"]) == 0.0


def test_empty_answers() -> None:
    assert anls("", [""]) == 1.0
    assert anls("", ["abc"]) == 0.0
    assert anls("abc", []) == 0.0


def test_custom_threshold() -> None:
    assert anls("ab", ["ax"], tau=0.6) == pytest.approx(0.5)
