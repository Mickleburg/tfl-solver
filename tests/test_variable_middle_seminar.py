"""Independent semantics for revised seminar constructions.

Finite regression only: the general negative claims require the written Yu
arguments, not success on these bounded families.
"""
from functools import lru_cache
import json
from pathlib import Path
import re

import pytest

from tfl.cfg import parse_cfg
from tfl.lang import Language
from tfl.parse import cyk
from tfl.pda import PDA, Transition
from tfl.pump import defeats_dcfl
from tfl.words import iter_words

FIXTURE = Path(__file__).parent/'fixtures/seminar_dpda/variable-middle.json'
REVERSE_GRAMMAR = '''S -> a S a | b S b | a M a | b M b
M -> a V b
V -> a V | b V | a | b'''
SAME_MARKERS = '''S -> a S a | b S b | a T a
T -> a T | b T | eps'''
SAME_MARKERS_POSITIVE = '''S -> a R a | b R b
R -> a R a | b R b | a U a
U -> a U | b U | a | b'''


@lru_cache(maxsize=None)
def split_language(word, *, mirror=True, equal_markers=False, positive=True):
    for k in range(1 if positive else 0, (len(word)-2)//2+1):
        left, right = word[:k], word[len(word)-k:] if k else ''
        middle = word[k:len(word)-k] if k else word
        if (right == (left[::-1] if mirror else left)
                and len(middle) >= (3 if positive else 2)
                and middle[0] == 'a' and middle[-1] == ('a' if equal_markers else 'b')):
            return True
    return False


def test_positive_reverse_pda_and_grammar_match_independent_splits():
    raw = json.loads(FIXTURE.read_text(encoding='utf-8'))
    machine = PDA(start=raw['start'], start_stack=tuple(raw['start_stack']),
        accepting=frozenset(raw['finals']), accept_by='state', transitions=tuple(
            Transition(t['from'], t['read'] or '', tuple(t['pop']), tuple(t['push']), t['to'])
            for t in raw['transitions']))
    assert not machine.is_deterministic()
    grammar = parse_cfg(REVERSE_GRAMMAR)
    cnf = grammar.chomsky_normal_form()
    for word in iter_words('ab', 9):
        expected = split_language(word)
        assert machine.accepts(word).value == expected, word
        assert cyk(grammar, word, cnf) == expected, word
    # These words distinguish the confirmed nonempty formulation from the old body.
    assert not split_language('ab')
    assert not split_language('aaba')
    assert split_language('aabba')


@pytest.mark.parametrize('positive,description', [(False, SAME_MARKERS), (True, SAME_MARKERS_POSITIVE)])
def test_equal_markers_grammars_and_normal_form(positive, description):
    grammar = parse_cfg(description)
    cnf = grammar.chomsky_normal_form()
    for word in iter_words('ab', 9):
        expected = split_language(word, equal_markers=True, positive=positive)
        assert cyk(grammar, word, cnf) == expected, word
        if not positive:
            match = re.fullmatch(r'(b*)a[ab]*a(b*)', word)
            assert expected == bool(match and len(match[1]) == len(match[2])), word
    assert split_language('aa', equal_markers=True, positive=False)
    assert not split_language('aa', equal_markers=True)


@pytest.mark.parametrize('p', [1, 2, 4])
def test_reverse_pair_excludes_both_yu_alternatives(p):
    n = 2*p+2
    x, y, z = 'a'*(n+2)+'bb'+'a'*n, 'a', 'aabb'+'a'*n+'bb'+'a'*(n+2)
    result = defeats_dcfl(Language(split_language, 'ab', 'nonempty reversed edges'),
                          x, y, z, p, powers=(0, 2))
    assert result.value is True, result


@pytest.mark.parametrize('positive', [False, True])
@pytest.mark.parametrize('p', [1, 2, 4])
def test_equal_marker_pairs_exclude_both_yu_alternatives(p, positive):
    n = 2*p+2
    x = 'b'*n+('aba' if positive else 'aa')+'b'*(n-1)
    predicate = lambda word: split_language(word, equal_markers=True, positive=positive)
    result = defeats_dcfl(Language(predicate, 'ab', 'equal distinguished letters'),
                          x, 'b', 'ba'+'b'*n, p, powers=(0, 2))
    assert result.value is True, result


def test_copy_regular_slice_has_exactly_the_claimed_language():
    pattern = re.compile(r'a+b+aaba+b+')
    target = re.compile(r'(a+)(b+)aab\1\2')
    for word in iter_words('ab', 12):
        actual = bool(pattern.fullmatch(word)) and split_language(word, mirror=False)
        assert actual == bool(target.fullmatch(word)), word
