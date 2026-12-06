"""Independent checks of the new worked examples in the printable introduction."""
import re

import pytest

from tfl.attr import parse_attr_grammar
from tfl.cfg import parse_cfg
from tfl.lang import from_predicate
from tfl.parse import cyk
from tfl.pda import PDA, Transition
from tfl.pump import defeats_cf
from tfl.words import iter_words
from tools.build_rk2_basics_pdf import grammar_blocks, pda_data, source_text, stack_trace

GRAMMARS = grammar_blocks(source_text())


def accepts_text(text, alphabet, length, predicate):
    grammar = parse_cfg(text)
    cnf = grammar.chomsky_normal_form()
    for word in iter_words(alphabet, length):
        assert cyk(grammar, word, cnf) == predicate(word), word


def shifted_unequal(word):
    match = re.fullmatch(r'(a*)(b*)(c*)', word)
    if not match:
        return False
    i, j, k = map(len, match.groups())
    return i != j or i != k + 1


def shifted_equal(word):
    match = re.fullmatch(r'(a*)(b*)(c*)', word)
    if not match:
        return False
    i, j, k = map(len, match.groups())
    return i == j == k + 1


def test_grammar_bases_and_both_inclusions_on_short_words():
    accepts_text(GRAMMARS['cfg'], '01', 9,
                 lambda w: bool(re.fullmatch(r'0*1*', w)) and w.count('1') == w.count('0') + 2)


def test_marked_counter_is_a_real_dpda_and_its_trace_matches_the_printed_diagram():
    data = pda_data()
    pda = PDA(data['start'], tuple(data['start_stack']), tuple(
        Transition(row['from'], row['read'] or '', tuple(row['pop']), tuple(row['push']), row['to'])
        for row in data['transitions']), frozenset(data['finals']), data['accept_by'])
    assert pda.is_deterministic()
    for word in iter_words('01#', 7):
        match = re.fullmatch(r'(0*)#(1*)', word)
        expected = bool(match) and len(match[1]) == len(match[2])
        assert pda.accepts(word).value == expected, word
    assert stack_trace(data) == [
        ('ε', 'push', ('Z',)), ('0', 'push', ('A', 'Z')),
        ('00', 'push', ('A', 'A', 'Z')), ('00#', 'pop', ('A', 'A', 'Z')),
        ('00#1', 'pop', ('A', 'Z')), ('00#11', 'pop', ('Z',)),
    ]
    assert pda.accepts('#').value is True
    assert pda.accepts('').value is False
    assert pda.accepts('0#11').value is False


def test_shifted_inequality_union_is_cf_including_empty_blocks():
    accepts_text(GRAMMARS['union'], 'abc', 7, shifted_unequal)
    assert shifted_unequal('')
    assert not shifted_unequal('ab')
    # This is deliberately not the unshifted seminar/training language.
    assert shifted_unequal('abc')
    for word in iter_words('abc', 7):
        regular_form = bool(re.fullmatch(r'a*b*c*', word))
        assert shifted_equal(word) == (regular_form and not shifted_unequal(word)), word


@pytest.mark.parametrize('p', [1, 2, 3, 4])
def test_every_small_pumping_split_is_defeated_for_both_negative_proofs(p):
    triple = from_predicate(lambda w: bool(re.fullmatch(r'a*b*c*', w))
                            and w.count('a') == w.count('b')
                            and w.count('c') == 2 * w.count('a'), 'abc')
    assert defeats_cf(triple, 'a' * p + 'b' * p + 'c' * (2 * p), p, powers=(2,)).value is True
    shifted = from_predicate(shifted_equal, 'abc')
    assert defeats_cf(shifted, 'a' * (p + 1) + 'b' * (p + 1) + 'c' * p,
                      p, powers=(2,)).value is True


def test_chomsky_form_and_intermediate_steps_preserve_the_language():
    source, middle, result = [parse_cfg(GRAMMARS[name]) for name in ('cnf-before', 'cnf-middle', 'cnf-after')]
    for rule in result.productions:
        assert result.start not in rule.rhs
        assert (len(rule.rhs) == 2 and all(s in result.nonterminals for s in rule.rhs)
                or len(rule.rhs) == 1 and rule.rhs[0] in result.terminals
                or not rule.rhs and rule.lhs == result.start), rule
    cnfs = [source.chomsky_normal_form(), middle.chomsky_normal_form(), result]
    for word in iter_words('abc', 7):
        match = re.fullmatch(r'(a*)(c*)(b*)', word)
        expected = bool(match) and len(match[1]) == len(match[3])
        for grammar, cnf in zip((source, middle, result), cnfs):
            assert cyk(grammar, word, cnf) == expected, (grammar, word)


def test_left_recursion_and_the_printed_ll1_table():
    before, after = [parse_cfg(GRAMMARS[name]) for name in ('left-before', 'left-after')]
    assert not before.is_ll1()
    assert after.is_ll1()
    for name in ('left-before', 'left-after'):
        accepts_text(GRAMMARS[name], 't+', 9, lambda w: bool(re.fullmatch(r't(?:\+t)*', w)))
    assert after.nullable() == {'R'}
    assert after.first_k() == {'E': {('t',)}, 'R': {('+',), ()}, 'T': {('t',)}}
    assert after.follow_k() == {'E': {('$',)}, 'R': {('$',)}, 'T': {('+',), ('$',)}}
    table, conflicts = after.ll1_table()
    assert not conflicts
    assert set(table) == {('E', 't'), ('T', 't'), ('R', '+'), ('R', '$')}
    assert table['R', '$'][0].is_epsilon


def test_lr0_states_and_the_comparison_conflict():
    grammar = parse_cfg(GRAMMARS['lr'])
    states, edges = grammar.lr0_states()
    assert len(states) == 7
    assert len(edges) == 8
    assert grammar.is_lr0()
    comparison = parse_cfg('S -> x A\nA -> y A | y')
    assert not comparison.is_lr0()
    assert any(conflict.kind == 'shift/reduce' for conflict in comparison.lr0_conflicts())


def test_attribute_meanings_zero_case_and_both_semantic_conditions():
    text = GRAMMARS['attrs']
    grammar = parse_attr_grammar(text)
    changed = parse_attr_grammar(text.replace('2 * S.a + 1', 'S.a + 2'))
    for word in iter_words('ab', 8):
        proper = bool(re.fullmatch(r'a*b*', word))
        assert grammar.accepts(word).value == (proper and word.count('b') == 2 * word.count('a') + 1), word
        assert changed.accepts(word).value == (proper and word.count('b') == word.count('a') + 2), word


def test_printable_scope_has_all_pages_and_does_not_quote_the_training_solutions():
    source = source_text()
    assert len(source.split('<!-- page -->')) == 8
    assert re.findall(r'### Пример (П\d)\.', source) == [f'П{i}' for i in range(1, 10)]
    assert '<details>' not in source
    assert '{{PDA_TABLE}}' in source and '{{LR_STATES}}' in source
