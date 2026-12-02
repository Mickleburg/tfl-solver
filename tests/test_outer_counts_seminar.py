"""Independent split oracle, CFG, and finite checks of a general Yu proof."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import re

import pytest

from tfl.cfg import parse_cfg
from tfl.lang import Language
from tfl.parse import cyk
from tfl.pump import defeats_dcfl
from tfl.words import iter_words
from tfl.pda import PDA, Transition


GRAMMAR = '''S -> B a T b B | C a H a C
H -> C a H a C | C a T b C
C -> b C | eps
B -> b B | b
T -> a T | b T | a | b'''


@lru_cache(maxsize=None)
def split_oracle(word):
    return any(word[left] == 'a' and word[right] == 'b'
               and word[:left].count('a') == word[right+1:].count('a')
               for left in range(1, len(word)-3)
               for right in range(left+2, len(word)-1))


def complement_slice(word):
    match = re.fullmatch(r'(a+)b(a+)(?:b(a+))?', word)
    if not match:
        return False
    i, j = len(match[1]), len(match[2])
    return i <= j+1 if match[3] is None else i+j <= len(match[3])+1


def test_presented_pda_matches_the_independent_split_oracle():
    path = Path(__file__).parent/'fixtures/seminar_dpda/outer-counts.json'
    raw = json.loads(path.read_text(encoding='utf-8'))
    machine = PDA(start=raw['start'], start_stack=tuple(raw['start_stack']),
        accepting=frozenset(raw['finals']), accept_by='state', transitions=tuple(
            Transition(t['from'], t['read'] or '', tuple(t['pop']), tuple(t['push']), t['to'])
            for t in raw['transitions']))
    assert not machine.is_deterministic()
    for word in iter_words('ab', 10):
        assert machine.accepts(word).value == split_oracle(word), word
    for word in ['babbb', 'aaaba', 'a'*20+'abb'+'a'*20, 'a'*20+'abb'+'a'*21]:
        assert machine.accepts(word).value == split_oracle(word), word


def test_grammar_and_complement_match_independent_split_oracle():
    grammar = parse_cfg(GRAMMAR)
    normal = grammar.chomsky_normal_form()
    for word in iter_words('ab', 10):
        assert cyk(grammar, word, normal) == split_oracle(word), word
        in_domain = re.fullmatch(r'a+ba+(?:ba+)?', word) is not None
        assert complement_slice(word) == (in_domain and not split_oracle(word)), word
    assert split_oracle('babbb')  # Both counters zero, all parts nonempty.
    assert split_oracle('aaaba')  # Both counters one.
    assert not split_oracle('aaba')


def test_arithmetic_characterizations_cover_both_boundary_choices():
    for i, j in product(range(1, 16), repeat=2):
        assert split_oracle('a'*i+'b'+'a'*j) == (i >= j+2)
    for i, j, k in product(range(1, 11), repeat=3):
        assert split_oracle('a'*i+'b'+'a'*j+'b'+'a'*k) == (i+j >= k+2)


@pytest.mark.parametrize('p', [1, 2, 4])
def test_yu_witness_defeats_all_splits_in_finite_regression(p):
    n = 2*p+6
    x, y, z = 'a'*n+'b'+'a'*(n-3), 'aa', 'ab'+'a'*(2*n-3)
    # Check actual original-language exclusion too, not just arithmetic syntax.
    assert not split_oracle(x+y) and not split_oracle(x+z)
    result = defeats_dcfl(Language(complement_slice, 'ab', 'complement slice'),
                          x, y, z, p, powers=(0, 2))
    assert result.value is True, result


def test_count_analog_is_retrieved_without_confusing_equality_of_words():
    from tfl.intake import analyse, load_seminar_index
    index = load_seminar_index()
    expected = 'sem-2026-11-21-outer-a-counts'
    for text in (
        'Определить КС и ДКС языка {w1 a w2 b w3 | w1,w2,w3 in {a,b}+, |w1|_a=|w3|_a}',
        'Определить КС и ДКС языка {w₁ a w₂ b w₃ | w₁,w₂,w₃∈{a,b}⁺, |w₁|ₐ=|w₃|ₐ}',
    ):
        result = analyse(text, 'семинар', seminar_index=index)
        assert result.seminar_similar and result.seminar_similar[0][1]['id'] == expected
    other = analyse('Определить КС и ДКС языка {w1 a w2 b w3 | w1=w3^R}',
                    'семинар', seminar_index=index)
    assert not any(record['id'] == expected for _, record in other.seminar_similar)
