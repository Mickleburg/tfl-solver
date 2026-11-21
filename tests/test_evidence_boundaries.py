"""Independent mathematical counterexamples for plausible false proofs.

Inspired by the public upstream false-proof audit, without importing its
code, models, confidence scores or dependencies. A correct final verdict
does not rehabilitate an invalid intermediate claim.
"""
from tfl.automata import DFA, dfa_of
from tfl.cfg import parse_cfg
from tfl.lang import from_predicate
from tfl.myhill import distinguishing_suffix
from tfl.parse import recognize
from tfl.pump import defeats_regular, nonregular_by_pumping
from tfl.words import iter_words


def test_one_failed_split_does_not_refute_pumping_for_a_regular_language():
    even = from_predicate(lambda w: len(w) % 2 == 0, 'ab')
    word = 'aabb'
    # The convenient split y=a exits at i=2; y=aa stays for EVERY i by parity.
    assert 'aaabb' not in even
    result = defeats_regular(even, word, p=2)
    assert result.value is False
    x, y, z = result.witness
    assert x + y + z == word and y and (len(y) % 2 == 0)
    assert all(x + y * i + z in even for i in range(20))


def test_success_for_small_p_does_not_prove_general_nonregularity():
    language = from_predicate(lambda w: w == 'a' * w.count('a') + 'b' * w.count('a'), 'ab')
    result = nonregular_by_pumping(language, lambda p: 'a' * p + 'b' * p, upto=4)
    assert result.value is None


def test_finite_regex_can_match_an_infinite_language_up_to_the_test_boundary():
    candidate = dfa_of('ab|aabb|aaabbb')
    def intended(w):
        return bool(w) and w == 'a' * w.count('a') + 'b' * w.count('a')
    assert all(candidate.accepts(w) == intended(w) for w in iter_words('ab', 7))
    assert intended('aaaabbbb') and not candidate.accepts('aaaabbbb')


def test_residue_classes_break_a_plausible_nerode_family():
    machine = DFA(frozenset('ab'), 0, frozenset({0}), {
        (q, letter): (q + delta) % 3
        for q in range(3) for letter, delta in [('a', 1), ('b', -1)]
    })
    # Initial pairs look diagonal; the pair i=2, j=5 disproves the claimed rule.
    for i in (2, 3, 4):
        for j in (2, 3, 4):
            assert machine.accepts('a' * j + 'b' * i) == (i == j)
    assert machine.accepts('a' * 5 + 'b' * 2)
    # Complete product search, not finite suffix sampling: same residual state.
    assert distinguishing_suffix(machine, 2 % 3, 5 % 3) is None
    # Positive control: a checker returning None for every pair must fail here.
    suffix = distinguishing_suffix(machine, 2, 0)
    assert suffix is not None
    assert machine.accepts('aa' + suffix) != machine.accepts(suffix)


def test_dropping_a_table_conflict_is_not_a_grammar_certificate():
    grammar = parse_cfg('S -> a S B | eps\nB -> b | eps')
    table, conflicts = grammar.ll1_table()
    assert not grammar.is_ll1() and conflicts
    assert len(table['B', 'b']) == 2
    priority = {cell: rules[:1] for cell, rules in table.items()}
    assert all(len(rules) == 1 for rules in priority.values())
    # A genuine deterministic table must still be accepted; otherwise a
    # blanket "reject all grammars" implementation could pass the negative test.
    valid = parse_cfg('S -> a S b | eps')
    valid_table, valid_conflicts = valid.ll1_table()
    assert valid.is_ll1() and not valid_conflicts
    assert all(len(rules) == 1 for rules in valid_table.values())


def test_non_ll1_grammar_does_not_make_its_language_non_ll1():
    bad = parse_cfg('S -> a A | a B\nA -> a\nB -> b')
    good = parse_cfg('S -> a C\nC -> a | b')
    assert not bad.is_ll1() and good.is_ll1()
    # Both grammars have exactly two derivable words, aa and ab, by their rules.
    for word in iter_words('ab', 3):
        assert recognize(bad, word) == recognize(good, word) == (word in {'aa', 'ab'})
