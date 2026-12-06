"""Word statistics and inherited-counter variants, checked independently."""
from functools import lru_cache
import re

import pytest

from tfl.attr import parse_attr_grammar
from tfl.cfg import parse_cfg
from tfl.parse import cyk
from tfl.words import iter_words

RUN_GRAMMAR = '''R -> S ; 2 * S.m <= S.a
S -> b S S ; S0.a := S1.a + S2.a, S0.p := S1.p + 1, S0.m := max(S1.p + 1, S1.m, S2.m)
S -> a S a ; S0.a := S1.a + 2, S0.p := 0, S0.m := S1.m
S -> a ; S.a := 1, S.p := 0, S.m := 0'''
DEPTH_GRAMMAR = '''S -> a P a ; P.i := 1
S -> b P b ; P.i := 1
P -> a P a ; P1.i := P0.i + 1
P -> b P b ; P1.i := P0.i + 1
P -> T ; T.i := P.i
T -> a T ; T1.i := T0.i - 1
T -> b T ; T1.i := T0.i - 1
T -> c T ; T1.i := T0.i - 1
T -> c T ; T1.i := T0.i
T -> eps ; T.i == 0'''


def max_run(word,letter):
    return max((len(run) for run in re.findall(letter+'+',word)),default=0)


@pytest.mark.parametrize('comparison', ['<=', '>='])
def test_synthesized_word_statistics_and_root_filter(comparison):
    grammar=parse_attr_grammar(RUN_GRAMMAR.replace('<=', comparison))
    base=parse_cfg('S -> b S S | a S a | a')
    cnf=base.chomsky_normal_form()
    for word in iter_words('ab',7):
        left, right = 2*max_run(word,'b'), word.count('a')
        condition = left <= right if comparison == '<=' else left >= right
        expected=cyk(base,word,cnf) and condition
        assert grammar.accepts(word).value == expected,word
    assert grammar.accepts('baa').value is True
    assert cyk(base,'bbaaa',cnf)
    assert grammar.accepts('bbaaa').value is (comparison == '>=')
    assert grammar.accepts('a').value is (comparison == '<=')
    assert grammar.accepts('bbbaaaaaa').value is True


def test_all_parses_compute_the_same_intrinsic_statistics():
    grammar=parse_attr_grammar(RUN_GRAMMAR)
    for word in iter_words('ab',6):
        trees,truncated=grammar.derivations(word)
        assert not truncated
        for tree in trees:
            evaluation=grammar.evaluate(tree)
            root=tree.children[0]
            assert evaluation.values[id(root),'a']==word.count('a')
            assert evaluation.values[id(root),'p']==len(word)-len(word.lstrip('b'))
            assert evaluation.values[id(root),'m']==max_run(word,'b')


@lru_cache(maxsize=None)
def counter_predicate(word,depth_dependent=True):
    for n in range(1,len(word)//2+1):
        outer=word[:n]
        if set(outer)-set('ab') or word[-n:]!=outer[::-1]:continue
        middle=word[n:-n]
        required=n if depth_dependent else 1
        if middle.count('a')+middle.count('b')<=required<=len(middle):return True
    return False


@pytest.mark.parametrize('depth_dependent',[False,True])
def test_decreasing_counter_matches_the_split_predicate(depth_dependent):
    description=DEPTH_GRAMMAR
    if not depth_dependent:description=description.replace('P0.i + 1','P0.i')
    grammar=parse_attr_grammar(description)
    for word in iter_words('abc',5):
        assert grammar.accepts(word).value==counter_predicate(word,depth_dependent),word
    assert grammar.accepts('aaaaaaa').value is (not depth_dependent)
    for word in ['aaa','bcb','acca','aaccaa','aaabaa']:
        assert grammar.accepts(word).value==counter_predicate(word,depth_dependent),word
    for outer in ['aa','ab','ba','bb','aba']:
        for middle in ['','a','c','ab','ac','cc','abc','ccc','abcc']:
            word=outer+middle+outer[::-1]
            assert grammar.accepts(word).value==counter_predicate(word,depth_dependent),word


@pytest.mark.parametrize('outer_increment',[False,True])
def test_literal_positive_counter_has_no_valid_completed_parse(outer_increment):
    description=DEPTH_GRAMMAR.replace('T0.i - 1','T0.i + 1')
    if not outer_increment:description=description.replace('P0.i + 1','P0.i')
    grammar=parse_attr_grammar(description)
    for word in iter_words('abc',5):
        assert grammar.accepts(word).value is False,word


def test_palindrome_pair_counters_match_word_counts():
    grammar=parse_attr_grammar('''S -> P ; P.a == P.b
P -> a P a ; P0.a := P1.a + 1, P0.b := P1.b
P -> b P b ; P0.a := P1.a, P0.b := P1.b + 1
P -> eps ; P.a := 0, P.b := 0''')
    for word in iter_words('ab',8):
        expected=(len(word)%2==0 and word==word[::-1] and word.count('a')==word.count('b'))
        assert grammar.accepts(word).value==expected,word
    assert grammar.accepts('abaaba').value is False
    assert grammar.accepts('ababbaba').value is True
