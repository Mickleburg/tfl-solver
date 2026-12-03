"""Independent interleaving oracle and exact language controls."""
from functools import lru_cache

import pytest

from tfl.automata import DFA, counterexample, dfa_of
from tfl.composition import BudgetExceeded
from tfl.shuffle_factor import finite_shuffle_quotient
from tfl.words import iter_words


@lru_cache(maxsize=None)
def interleavings(left, right):
    if not left:return frozenset({right})
    if not right:return frozenset({left})
    return frozenset({left[0]+w for w in interleavings(left[1:],right)}
                     | {right[0]+w for w in interleavings(left,right[1:])})


def test_recovers_a_factor_by_exact_comparison():
    source = dfa_of('aac|aca|caa|acc|cac')
    factor = finite_shuffle_quotient(source, ['c']).minimize()
    assert counterexample(factor, dfa_of('aa|ac')) is None


@pytest.mark.parametrize('description,words', [
    ('(a|b)*ab', ['a','bb']), ('a*b*', ['ab','ba']),
    ('aac|aca|caa|aaaa', ['c','aa']), ('(a|b)*', ['','ab']),
])
def test_matches_every_explicit_interleaving_in_small_words(description,words):
    source = dfa_of(description)
    # Keep both input symbols even for a sparse regular expression.
    source = DFA(frozenset('abc') if 'c' in description else frozenset('ab'),
                 source.start, source.finals, source.delta)
    factor = finite_shuffle_quotient(source, words)
    for word in iter_words('ab', 5):
        expected = all(source.accepts(shuffled) for v in words
                       for shuffled in interleavings(word,v))
        assert factor.accepts(word) == expected, word


def test_epsilon_factor_preserves_the_source_and_duplicate_words_do_not_matter():
    source = dfa_of('(ab)*a')
    assert counterexample(finite_shuffle_quotient(source,['','']),source) is None


def test_one_missing_interleaving_is_enough_to_reject():
    factor = finite_shuffle_quotient(dfa_of('aac|aca'), ['c'])
    assert not factor.accepts('aa')  # The omitted interleaving is caa.


def test_budget_is_unknown_and_invalid_factor_is_rejected():
    with pytest.raises(BudgetExceeded):
        finite_shuffle_quotient(dfa_of('aac|aca|caa'), ['c'], max_states=1)
    with pytest.raises(ValueError):
        finite_shuffle_quotient(dfa_of('a*'), [])
    with pytest.raises(ValueError):
        finite_shuffle_quotient(dfa_of('a*'), ['b'])


def test_search_checks_the_entire_shuffle_and_counts_arguments():
    from tools.search_shuffle_factor import document,search
    from tfl.composition import parse_machine
    source=parse_machine(document(dfa_of('aac|aca|caa|acc|cac')))
    answer,result=search(source,['c'])
    assert result['exact']['equivalent']
    assert result['operations']==1
    assert result['sum_states']==5
    assert result['primitive_sizes']==[3,2]
    assert answer['formula']['op']=='shuffle'
    _,negative=search(parse_machine(document(dfa_of('aac|aca'))),['c'])
    assert not negative['exact']['equivalent']
    assert negative['exact']['counterexample']=='aac'


def test_cli_saves_only_an_exact_solution_and_reports_unknown(tmp_path,capsys):
    import json
    from tools.search_shuffle_factor import document,main
    source=tmp_path/'source.json';answer=tmp_path/'answer.json'
    source.write_text(json.dumps(document(dfa_of('aac|aca|caa'))),encoding='utf-8')
    assert main(['--source',str(source),'--factor','c','--out',str(answer)])==0
    assert answer.exists()
    assert main(['--source',str(source),'--factor','c','--max-states','1'])==2
    assert 'unknown' in capsys.readouterr().out
    missing=tmp_path/'must-not-exist.json'
    source.write_text(json.dumps(document(dfa_of('aac|aca'))),encoding='utf-8')
    assert main(['--source',str(source),'--factor','c','--out',str(missing)])==1
    assert not missing.exists()
