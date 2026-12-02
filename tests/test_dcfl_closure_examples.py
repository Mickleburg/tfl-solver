"""Конечные регрессии формализации; общие доказательства — в корпусе."""

import re

from tfl.cfg import parse_cfg
from tfl.intake import analyse, load_seminar_index
from tfl.parse import cyk
from tfl.words import iter_words


def unequal_block_counts(word):
    if re.fullmatch(r"a*b*c*", word) is None:
        return False
    i, j, k = (word.count(letter) for letter in "abc")
    return i != j or j != k


def equal_three_blocks(word):
    # Независимая конструкция ожидаемого слова, не отрицание предиката выше.
    n, remainder = divmod(len(word), 3)
    return remainder == 0 and word == "a" * n + "b" * n + "c" * n


def unequal_halves(word):
    if word.count("c") != 1:
        return False
    left, right = word.split("c")
    return left != right


def marked_copy(word):
    # Проверка по центральному символу и двум половинам, без split/count.
    middle = len(word) // 2
    return (
        len(word) % 2 == 1
        and word[middle] == "c"
        and set(word[:middle]) <= {"a", "b"}
        and word[:middle] == word[middle + 1:]
    )


def inequality_grammar():
    return parse_cfg("""
S -> D U | U D | E b T | F a T
D -> a D a | a D b | b D a | b D b | c
U -> a T | b T
T -> a T | b T | eps
E -> a E a | a E b | b E a | b E b | a T c
F -> a F a | a F b | b F a | b F b | b T c
""")


def test_block_complement_after_adding_invalid_shape():
    for word in iter_words("abc", 8):
        invalid_shape = re.fullmatch(r"a*b*c*", word) is None
        actual = not (unequal_block_counts(word) or invalid_shape)
        assert actual == equal_three_blocks(word), word
    # Простое дополнение исходного языка дополнительно содержит эти слова.
    for word in ("ba", "ca", "cb", "abcabc"):
        assert not unequal_block_counts(word)
        assert not equal_three_blocks(word)
    assert equal_three_blocks("")
    assert not unequal_block_counts("")
    assert unequal_block_counts("a")


def test_copy_is_exactly_complement_inside_regular_domain():
    for word in iter_words("abc", 8):
        inside_domain = re.fullmatch(r"[ab]*c[ab]*", word) is not None
        assert ((not unequal_halves(word)) and inside_domain) == marked_copy(word), word
    for word in ("", "ab", "cc", "acbc"):
        assert not unequal_halves(word)
        assert not marked_copy(word)
    assert marked_copy("c")
    assert not unequal_halves("c")
    assert unequal_halves("ac") and unequal_halves("ca")
    assert unequal_halves("acb")  # равные длины, несовпадающая буква
    assert not unequal_halves("abcab")


def test_inequality_grammar_matches_independent_predicate():
    grammar = inequality_grammar()
    cnf = grammar.chomsky_normal_form()
    for word in iter_words("abc", 6):
        assert cyk(grammar, word, cnf=cnf) == unequal_halves(word), word


def test_position_mismatch_at_either_end_and_with_empty_suffixes():
    grammar = inequality_grammar()
    cnf = grammar.chomsky_normal_form()
    for word in ("abbcbbb", "bbacbbb", "acb", "bca", "ca", "ac"):
        assert unequal_halves(word)
        assert cyk(grammar, word, cnf=cnf), word
    for word in ("c", "aca", "bbbcbbb", "cc"):
        assert not unequal_halves(word)
        assert not cyk(grammar, word, cnf=cnf), word


def test_explicit_grammar_for_unequal_neighbouring_counts():
    grammar = parse_cfg('''S -> P C | Q C | A R | A T
P -> a P b | B
Q -> a Q b | D
R -> b R c | E
T -> b T c | B
A -> a A | eps
B -> b B | b
C -> c C | eps
D -> a D | a
E -> c E | c''')
    cnf = grammar.chomsky_normal_form()
    for word in iter_words('abc', 7):
        assert cyk(grammar, word, cnf=cnf) == unequal_block_counts(word), word


def test_closure_analogs_are_retrieved_without_rewriting_false_hits():
    index = load_seminar_index()
    cases = (
        (
            "Является ли детерминированным язык "
            "{a^i b^j c^k | i != j или j != k}, i,j,k>=0?",
            "sem-2026-11-14-unequal-block-counts-dcfl",
        ),
        (
            "Является ли детерминированным язык "
            "{w c w' | w,w' in {a,b}*, w != w'}?",
            "sem-2026-11-14-unequal-words-dcfl",
        ),
    )
    for text, expected in cases:
        result = analyse(text, "семинар", seminar_index=index)
        assert result.seminar_similar
        assert result.seminar_similar[0][1]["id"] == expected
    unrelated = analyse("Доказать завершимость SRS ab -> ba", seminar_index=index)
    assert not any(
        record["id"] in {expected for _, expected in cases}
        for _, record in unrelated.seminar_similar
    )
