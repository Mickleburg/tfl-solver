"""Regression for a restricted mirrored language and the two alternatives of Yu.

Finite checks support the proof in corpus/knowledge/DCFL-YU-EXAMPLE.md;
they are not a decision procedure for deterministic context-freeness.
"""

import re

import pytest

from tfl.cfg import parse_cfg
from tfl.lang import Language
from tfl.parse import cyk
from tfl.pump import defeats_dcfl
from tfl.words import iter_words


def predicate(word: str) -> bool:
    if len(word) % 2:
        return False
    n = (len(word) - 2) // 2
    if n <= 0:
        return False
    left = word[:n]
    return (
        re.fullmatch(r"(?:a(?:bb)+)+", left) is not None
        and word[n:n + 2] == "ab"
        and word[n + 2:] == left[::-1]
    )


def witness(p: int) -> tuple[str, str, str]:
    n = 2 * p + 2
    return (
        "a" + "b" * n + "a" + "b" * (n - 1),
        "bba",
        "ba" + "b" * (n + 1) + "a" + "b" * n + "a",
    )


@pytest.mark.parametrize("p", range(1, 6))
def test_yu_pair_defeats_all_splits_by_doubling(p):
    language = Language(predicate, "ab", "restricted mirrored language")
    x, y, z = witness(p)
    n = 2 * p + 2
    first_w = "a" + "b" * n
    second_w = first_w * 2
    assert x + y == first_w + "ab" + first_w[::-1]
    assert x + z == second_w + "ab" + second_w[::-1]
    assert len(x) > p and y[0] == z[0]
    result = defeats_dcfl(language, x, y, z, p, powers=(2,))
    assert result.value is True, result


def test_grammar_matches_independent_predicate():
    grammar = parse_cfg("S -> a T a\nT -> b b T b b | b b C b b\nC -> S | a b")
    normal = grammar.chomsky_normal_form()
    for word in iter_words("ab", 10):
        assert cyk(grammar, word, normal) == predicate(word), word
    # Longer controls cover the recursive S and T alternatives separately.
    for left in ("abbbb", "abbabb", "abbbbabbbbbb", "abbabbabb"):
        word = left + "ab" + left[::-1]
        assert predicate(word)
        assert cyk(grammar, word, normal)


def test_domain_excludes_union_empty_blocks_and_empty_word():
    for left in ("", "a", "ab", "abbb", "aabb", "abba"):
        assert not predicate(left + "ab" + left[::-1])
    assert predicate("abbabbba")
