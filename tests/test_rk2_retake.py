"""Independent checks of the reconstructed RK2 cards and new exercises.

Finite word and pumping checks support the general proofs in the workbook.
They do not decide CFL/DCFL membership, or certify unfinished source cards.
"""
from collections import deque
from pathlib import Path
import re

import pytest

from tfl.cfg import parse_cfg
from tfl.lang import from_predicate
from tfl.parse import cyk
from tfl.pda import PDA, Transition
from tfl.pump import defeats_cf, defeats_dcfl
from tfl.words import iter_words
from tools.build_rk2_retake_pack import SOURCE, UNFINISHED, INCOMPLETE, cards, documents, write
from tools.check_task_answer import check_document, check_github_syntax

REAL = (SOURCE/'REAL-TASKS.md').read_text(encoding='utf-8')
NEW = (SOURCE/'PRACTICE.md').read_text(encoding='utf-8')
CARDS = {c['id']: c for c in cards(REAL, 'E', 20)+cards(NEW, 'G', 19)}


def occurrences(w, p):
    return sum(w.startswith(p, i) for i in range(len(w)))


def code(identifier):
    return re.findall(r'```text\n(.*?)\n```', CARDS[identifier]['solution'], re.S)[0]


def weighted_rows(identifier):
    rows = {}
    for line in CARDS[identifier]['solution'].splitlines():
        parts = [p.strip() for p in line.strip('|').split('|')]
        if len(parts) != 4 or parts[0] not in {'ε', 'a', 'b', 'bb', 'ab', 'ba'}:
            continue
        for letter, cell in zip('abc', parts[1:]):
            target, delta = cell.split(', ')
            rows[parts[0], letter] = target, int(delta.replace('−', '-'))
    assert rows
    return rows


def weighted_pda(identifier):
    rows = weighted_rows(identifier)
    changes = {0: {'Z₀': ('Z₀',), 'A': ('A',), 'B': ('B',)},
               1: {'Z₀': ('A', 'Z₀'), 'A': ('A', 'A'), 'B': ()},
               -1: {'Z₀': ('B', 'Z₀'), 'A': (), 'B': ('B', 'B')}}
    # Check that unit replacements agree with the public E01 stack table.
    for delta, marker in ((0, '0'), (1, '+1'), (-1, '−1')):
        line = next(s for s in CARDS['E01']['solution'].splitlines() if s.startswith(f'| {marker} |'))
        for top, cell in zip(('Z₀', 'A', 'B'), line.split('|')[2:5]):
            replacement = cell.strip().split('/')[1]
            tokens = () if replacement == 'ε' else tuple(re.findall(r'Z₀|A|B', replacement))
            assert tokens == changes[delta][top]
    transitions = []
    states = {h for h, _ in rows}
    for (state, letter), (target, delta) in rows.items():
        pending = f'{state}/{letter}/pending'
        for top in changes[0]:
            transitions.append(Transition(state, letter, (top,), changes[-1 if delta == -2 else delta][top],
                                          pending if delta == -2 else target))
        if delta == -2:
            for top in changes[0]:
                transitions.append(Transition(pending, '', (top,), changes[-1][top], target))
    for h in states:
        transitions.append(Transition(h, '', ('Z₀',), ('Z₀',), 'final'))
    return PDA('ε', ('Z₀',), tuple(transitions), frozenset({'final'}), 'state')


def ticket(w, weak=False):
    """Existential decomposition, independent of the filtered block formula."""
    return any(w[j:j+2] == 'aa'
               and (w[:j].count('a') <= n if weak else w[:j].count('a') < n)
               for j in range(len(w)-1)
               for n in range(1 if weak else 0, len(w)-j-1)
               if w[j+2:j+2+n] == 'b'*n)


def filtered_ticket(w, weak=False):
    return bool(re.fullmatch(r'a{2,}b+(?:aab+)?', w)) and ticket(w, weak)


def test_structure_all_twelve_types_and_no_answer_export_leak():
    assert not check_document(REAL)
    assert not check_document(NEW)
    # Literal regex anchors/end markers in inline code are not LaTeX formulas.
    assert not set(check_github_syntax(REAL))-{'math-in-code'}
    assert not set(check_github_syntax(NEW))-{'math-in-code'}
    assert set(CARDS) == {f'E{i:02}' for i in range(1,21)} | {f'G{i:02}' for i in range(1,20)}
    types = set()
    for c in CARDS.values():
        if c['id'].startswith('G'):
            types.update(map(int,re.search(r'Типы?: ([\d, ]+)\.',c['condition'])[1].split(', ')))
    assert types == set(range(1,13))
    exported = documents()
    study = exported['RETAKE-STUDY.txt']
    keys = exported['RETAKE-KEYS.txt']
    for c in CARDS.values():
        assert c['condition'] in study
        portable=lambda text:text.replace('из METHODS.md','из памятки RETAKE-STUDY.txt').replace('в METHODS.md','в памятке RETAKE-STUDY.txt')
        assert portable(c['hint']) in keys and portable(c['solution']) in keys
        assert c['solution'] not in study
    assert '<details>' not in study+keys
    assert 'Mickleburg' not in study+keys
    assert 'R04 старого набора' not in study
    assert 'METHODS.md' not in keys


def test_web_export_preserves_personal_progress(tmp_path):
    write(tmp_path)
    for name, text in documents().items():
        assert (tmp_path/name).read_text(encoding='utf-8') == text
    progress = tmp_path/'RETAKE-PROGRESS.txt'
    progress.write_text('Моя незавершённая попытка',encoding='utf-8')
    with pytest.raises(ValueError,match='Перезапись запрещена'):
        write(tmp_path)
    assert progress.read_text(encoding='utf-8') == 'Моя незавершённая попытка'


@pytest.mark.parametrize('identifier,positive,negative,weight',[
    ('E01','ab','bba',1),('G05','aba','bab',2)])
def test_weighted_tables_and_stack_against_overlapping_substring_counts(identifier,positive,negative,weight):
    pda = weighted_pda(identifier)
    rows = weighted_rows(identifier)
    for w in iter_words('abc',6):
        state, delta = 'ε', 0
        for letter in w:
            state, change = rows[state,letter]
            delta += change
        expected = occurrences(w,positive)-weight*occurrences(w,negative)
        assert delta == expected, w
        assert pda.accepts(w).value == (expected == 0), w
    assert occurrences('ababa','aba') == 2
    assert occurrences('ababa','bab') == 1


def test_pictured_regular_filter_is_exact_on_small_words():
    rows = {}
    for line in CARDS['E05']['solution'].splitlines():
        parts = [p.strip() for p in line.strip('|').split('|')]
        if len(parts)==3 and parts[0] in {'S','A','B','C','D','E','F','X'}:
            for letter, target in zip('ab',parts[1:]): rows[parts[0],letter]=target
    assert len(rows)==16
    for w in iter_words('ab',12):
        q='S'
        for letter in w: q=rows[q,letter]
        assert (q in {'S','A','B','C'}) == (occurrences(w,'ab')==occurrences(w,'baa')), w


def test_nonlinear_disjunction_and_printed_grammar():
    g=parse_cfg(code('E11')); normal=g.chomsky_normal_form()
    for n in range(5):
        for k in range(5):
            for j in range(5):
                for i in range(5):
                    predicate=i<j+n or j*j<i*i+k**3
                    assert predicate == (not(n==k==0 and i==j))
                    assert predicate == (i<j+2*n or j*j<i*i+k**3)
                    w='a'*n+'b'*k+'c'*j+'d'*i
                    assert cyk(g,w,normal)==predicate,w


@pytest.mark.parametrize('weak',[False,True])
def test_filtered_ticket_thresholds_match_all_existential_cuts(weak):
    offset=2 if weak else 1
    for m in range(2,7):
        for n in range(1,9):
            assert ticket('a'*m+'b'*n,weak)==(n>=m-offset)
            for k in range(1,9):
                w='a'*m+'b'*n+'aa'+'b'*k
                assert ticket(w,weak)==(n>=m-offset or k>=m+2-offset),w


@pytest.mark.parametrize('p',range(1,5))
@pytest.mark.parametrize('weak',[False,True])
def test_ticket_yu_both_alternatives_and_every_split(p,weak):
    m=2*p+6; offset=2 if weak else 1
    x='a'*m+'b'*(m-offset-2); y='bb'; z='baa'+'b'*(m+2-offset)
    L=from_predicate(lambda w:filtered_ticket(w,weak),'ab')
    result=defeats_dcfl(L,x,y,z,p,powers=(0,2))
    assert result.value is True,result


@pytest.mark.parametrize('p',range(1,5))
def test_new_yu_intro_pairs(p):
    n=2*p+3
    union=from_predicate(lambda w:bool(re.fullmatch(r'a*b*',w)) and
                        w.count('b') in {w.count('a'),2*w.count('a')},'ab')
    assert defeats_dcfl(union,'a'*n+'b'*(n-1),'b','b'*(n+1),p,powers=(2,)).value is True
    def crossing(w):
        m=re.fullmatch(r'(a*)(b*)(c*)',w)
        return bool(m) and (len(m[1])==len(m[2]) or len(m[2])==2*len(m[3]))
    L=from_predicate(crossing,'abc')
    assert defeats_dcfl(L,'a'*n+'b'*(n-2),'bb','b'+'c'*((n-1)//2),p,powers=(2,)).value is True


def test_strict_vs_weak_zero_exponent_is_a_real_semantic_difference():
    assert not ticket('aa')
    assert not ticket('aa',weak=True)  # G03 explicitly requires n>=1
    # With weak comparison AND n=0 allowed the decomposition u=ε, n=0 works.
    assert ''.count('a') <= 0


def summary(word):
    if not word: return (0,'','',0,0,0)
    prefix=suffix=1
    while prefix<len(word) and word[prefix]!=word[prefix-1]: prefix+=1
    while suffix<len(word) and word[-suffix-1]!=word[-suffix]: suffix+=1
    longest=max((j-i for i in range(len(word)+1) for j in range(i,len(word)+1)
                 if re.fullmatch(r'(?:ab)*',word[i:j])),default=0)
    return len(word),word[0],word[-1],prefix,suffix,longest


def combine(U,V):
    n,f,l,p,s,m=U; N,F,L,P,S,M=V
    if not n: return V
    if not N: return U
    if l==F: return n+N,f,L,p,S,max(m,M)
    g=l if s%2 else ('b' if l=='a' else 'a')
    h=F if P%2 else ('b' if F=='a' else 'a')
    return (n+N,f,L,n+P if p==n else p,s+N if S==N else S,
            max(m,M,s+P-(g=='b')-(h=='a')))


def test_longest_ab_attributes_on_all_cuts_and_three_way_compositions():
    for w in iter_words('ab',9):
        exact=summary(w)
        for cut in range(len(w)+1):
            assert combine(summary(w[:cut]),summary(w[cut:]))==exact,(w,cut)
        for first in range(len(w)+1):
            for second in range(first,len(w)+1):
                assert combine(combine(summary(w[:first]),summary(w[first:second])),summary(w[second:]))==exact


def test_length_three_boundary_attributes_count_only_crossing_occurrences():
    def value(w): return w[:2],w[-2:],occurrences(w,'aba')-occurrences(w,'bb')
    def cross(s,p,t):
        return sum((s+p).startswith(t,j) for j in range(len(s)) if j+len(t)>len(s))
    for w in iter_words('ab',10):
        for i in range(len(w)+1):
            p,s,d=value(w[:i]); P,S,D=value(w[i:])
            assert ((p+P)[:2],(s+S)[-2:],d+D+cross(s,P,'aba')-cross(s,P,'bb'))==value(w),(w,i)


def test_new_srs_description_has_both_reachability_directions_on_finite_slice():
    limit=7
    pending=deque('a'*n+'b'*n for n in range(1,limit//2+1)); seen=set(pending)
    while pending:
        w=pending.popleft()
        if len(w)>=limit: continue
        for i,x in enumerate(w):
            if x not in 'ab': continue
            nxt=w[:i]+('aa' if x=='a' else 'bc')+w[i+1:]
            if nxt not in seen: seen.add(nxt); pending.append(nxt)
    g=parse_cfg('S -> a S B | a S | a B\nB -> b C\nC -> c C | eps')
    normal=g.chomsky_normal_form()
    for w in iter_words('abc',6):
        m=re.fullmatch(r'(a+)((?:bc*)+)',w)
        expected=bool(m) and len(m[1])>=m[2].count('b')
        assert (w in seen)==expected,w
        assert cyk(g,w,normal)==expected,w


def test_new_cnf_and_left_recursion_against_independent_word_forms():
    cnf=parse_cfg(code('G11'))
    assert all(len(p.rhs)==2 and all(x in cnf.nonterminals for x in p.rhs)
               or len(p.rhs)==1 and p.rhs[0] in cnf.terminals for p in cnf.productions)
    assert all(cnf.start not in p.rhs for p in cnf.productions)
    for w in iter_words('ab',9):
        expected=bool(re.fullmatch(r'b+|a+b{2,}',w))
        assert cyk(cnf,w,cnf)==expected,w
    new=parse_cfg(code('G12')); normal=new.chomsky_normal_form()
    for w in iter_words('abcd',5):
        expected=bool(re.fullmatch(r'(?:(?:bc)?(?:ac|d)*a|b)',w))
        assert cyk(new,w,normal)==expected,w
    nullable=new.nullable(); edges={nt:set() for nt in new.nonterminals}
    for production in new.productions:
        for symbol in production.rhs:
            if symbol in edges: edges[production.lhs].add(symbol)
            if symbol not in nullable: break
    for nt in edges:
        pending=list(edges[nt]); seen=set()
        while pending:
            x=pending.pop(); assert x!=nt
            if x not in seen: seen.add(x); pending+=list(edges[x])


def test_printed_lr_positions_and_all_edges():
    g=parse_cfg('S -> A a | b\nA -> A c | b | eps')
    states,edges=g.lr0_states()
    printed=[]
    for line in code('G13').splitlines():
        _,items=line.split(': ',1)
        printed.append({x.replace(' ','').replace('·','•') for x in items.split('; ')})
    actual=[{str(item).replace(' ','') for item in state} for state in states]
    assert len(printed)==len(actual)
    renumber={i:actual.index(items) for i,items in enumerate(printed)}
    printed_edges={(0,'S'):1,(0,'A'):2,(0,'b'):3,(2,'a'):4,(2,'c'):5}
    assert {(renumber[i],x):renumber[j] for (i,x),j in printed_edges.items()}==edges
    assert {c.kind for c in g.lr0_conflicts()}=={'shift/reduce','reduce/reduce'}


@pytest.mark.parametrize('p',range(1,6))
def test_cf_pumping_new_copy_and_quadratic_tasks(p):
    def copy(w):
        m=re.fullmatch(r'(a+)(b+)(a+)(b+)',w)
        return bool(m) and m[1]==m[3] and m[2]==m[4]
    def quadratic(w):
        m=re.fullmatch(r'(a*)(b*)',w)
        return bool(m) and len(m[2])==len(m[1])*(len(m[1])+1)
    assert defeats_cf(from_predicate(copy,'ab'),'a'*p+'b'*p+'a'*p+'b'*p,p,powers=(2,)).value is True
    assert defeats_cf(from_predicate(quadratic,'ab'),'a'*p+'b'*(p*p+p),p,powers=(2,)).value is True


def test_crossed_mirror_filter_covers_all_decompositions():
    def original(w):
        return any(w==u+'a'+v+u[::-1]+'b'+v[::-1]
                   for a in range(1,len(w)) for b in range(1,len(w))
                   if 2*(a+b)+2==len(w)
                   for u in [w[:a]] for v in [w[a+1:a+1+b]])
    for w in iter_words('ab',10):
        m=re.fullmatch(r'(a+)(b+)(a+)(b+)',w)
        expected=bool(m) and len(m[1])==len(m[3])+1 and len(m[4])==len(m[2])+1
        assert (bool(m) and original(w))==expected,w


def test_small_ll_and_intersection_results():
    root1={'aba','aa'}; root2={'aab','ab'}
    assert {w[:2] for w in root1} & {w[:2] for w in root2}=={'aa','ab'}
    assert not { (w+'$')[:3] for w in root1} & {(w+'$')[:3] for w in root2}
    g=parse_cfg('S -> a S b | T\nT -> b T a | eps'); normal=g.chomsky_normal_form()
    result={w for w in iter_words('ab',9) if cyk(g,w,normal) and 'bb' not in w and w.count('a')%3==1}
    assert result=={'ab','ba'}
