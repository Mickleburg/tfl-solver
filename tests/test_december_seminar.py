"""Independent checks of the marked-mirror and alternative-equality languages."""
import json
from pathlib import Path
import re

import pytest

from tfl.cfg import parse_cfg
from tfl.lang import from_predicate
from tfl.parse import cyk
from tfl.pda import PDA, Transition
from tfl.words import iter_words

FIX = Path(__file__).parent / 'fixtures/seminar_dec05'
G = 'S -> a S b | A\nA -> a A a | b A b | c'
H = '''S -> a U | a V | b W | c
U -> a U b | a V b | b W b | c b
V -> a V a | b W a | c a
W -> a V b | b W b | c b'''
UNION = '''S -> a S d | T | A Q D
T -> b T | C
C -> c C | eps
A -> a A | eps
Q -> b Q c | eps
D -> d D | eps'''


def load(name):
    data = json.loads((FIX / (name + '.json')).read_text(encoding='utf-8'))
    return PDA(data['start'], tuple(data['start_stack']), tuple(
        Transition(row['from'], row['read'] or '', tuple(row['pop']), tuple(row['push']), row['to'])
        for row in data['transitions']), frozenset(data['finals']), data['accept_by'])


def mirror_predicate(word):
    if word.count('c') != 1 or set(word) - set('abc'):
        return False
    left, right = word.split('c')
    for n in range(len(left) + 1):
        if left.startswith('a' * n) and right == left[n:][::-1] + 'b' * n:
            return True
    return False


def union_predicate(word):
    match = re.fullmatch(r'(a*)(b*)(c*)(d*)', word)
    if match is None:
        return False
    m, n, k, i = map(len, match.groups())
    return i == m or n == k


def test_mls_grammar_eliminates_conflicts_without_changing_short_words():
    original, adapted = parse_cfg(G), parse_cfg(H)
    assert not original.is_lr0()
    assert adapted.is_lr0(), adapted.lr0_conflicts()
    original_cnf, adapted_cnf = original.chomsky_normal_form(), adapted.chomsky_normal_form()
    for word in iter_words('abc', 7):
        expected = mirror_predicate(word)
        assert cyk(original, word, original_cnf) == expected, word
        assert cyk(adapted, word, adapted_cnf) == expected, word


@pytest.mark.parametrize('name,alphabet,length,predicate', [
    ('mirror', 'abc', 7, mirror_predicate),
    ('union', 'abcd', 6, union_predicate),
])
def test_pdas_against_direct_language_definitions(name, alphabet, length, predicate):
    machine = load(name)
    assert machine.is_deterministic()
    for word in iter_words(alphabet, length):
        assert machine.accepts(word).value == predicate(word), word


def test_union_grammar_zero_exponents_and_each_required_branch():
    grammar, machine = parse_cfg(UNION), load('union')
    cnf = grammar.chomsky_normal_form()
    for m in range(5):
        for n in range(5):
            for k in range(5):
                for i in range(5):
                    word = 'a' * m + 'b' * n + 'c' * k + 'd' * i
                    expected = i == m or n == k
                    assert cyk(grammar, word, cnf) == expected, word
                    assert machine.accepts(word).value == expected, word
    assert machine.accepts('').value is True
    assert machine.accepts('a').value is True
    assert machine.accepts('d').value is True
    assert machine.accepts('bd').value is False
    assert machine.accepts('bbddd').value is False
    assert machine.accepts('abbd').value is True  # clear unpaired b, count the already read d
    assert machine.accepts('abcdd').value is True  # inner equality ignores outer mismatch


def test_ll_bounded_residual_argument_and_crossed_completions():
    for lookahead in range(1, 5):
        for r in range(1, 6):
            assert union_predicate('a' * (r + lookahead) + 'bc')
            assert union_predicate('a' * (r + lookahead) + 'b' + 'd' * (r + lookahead))
            for s in range(1, 6):
                if r != s:
                    assert not union_predicate('a' * (s + lookahead) + 'b' + 'd' * (r + lookahead))


def test_ll_substitution_words_and_forbidden_splices():
    for n in range(2, 12):
        assert mirror_predicate('a' * n + 'c' + 'a' * n)
        assert mirror_predicate('a' * n + 'c' + 'b' * n)
        for j in range(1, n):
            for i in range(1, n + 1):
                assert not mirror_predicate('a' * n + 'c' + 'b' * (n - j) + 'a' * i)
