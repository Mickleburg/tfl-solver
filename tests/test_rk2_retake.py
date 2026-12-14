"""Independent checks of the reconstructed RK2 cards and new exercises.

Finite word and pumping checks support the general proofs in the workbook.
They do not decide CFL/DCFL membership or reconstruct missing exam text.
"""
from collections import deque
from functools import lru_cache
from itertools import product
import re

import pytest

from tfl.cfg import parse_cfg
from tfl.intake import analyse
from tfl.lang import from_predicate
from tfl.parse import cyk
from tfl.pda import PDA, Transition
from tfl.pump import defeats_cf, defeats_dcfl
from tfl.srs import parse_srs
from tfl.words import iter_words
from tools.build_rk2_retake_pack import SOURCE, cards, documents, write
from tools.check_task_answer import check_document, check_github_syntax

REAL = (SOURCE/'REAL-TASKS.md').read_text(encoding='utf-8')
NEW = (SOURCE/'PRACTICE.md').read_text(encoding='utf-8')
CARDS = {c['id']: c for c in cards(REAL, 'E', 20)+cards(NEW, 'G', 31)}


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
    assert set(CARDS) == {f'E{i:02}' for i in range(1,21)} | {f'G{i:02}' for i in range(1,32)}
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
    assert not re.search(r'(?<!\w)[A-Za-z]:[\\/]|AUTHENTICATED_LOGIN|Bearer [A-Za-z0-9]',study+keys)
    assert 'R04 старого набора' not in study
    assert 'METHODS.md' not in keys
    route=(SOURCE/'README.md').read_text(encoding='utf-8').split('## Маршрут',1)[1].split('## Покрытие типов',1)[0]
    assert set(re.findall(r'\b[EG]\d\d\b', route)) == set(CARDS)
    for identifier in ('E16', 'E19', 'E20'):
        assert 'Учебный вариант' in CARDS[identifier]['condition']
    assert all('не завершена' not in card['solution'] for card in CARDS.values())
    assert 'PCRE2' in study and 'растущий с p' in study


def test_web_export_preserves_personal_progress(tmp_path):
    write(tmp_path)
    for name, text in documents().items():
        assert (tmp_path/name).read_text(encoding='utf-8') == text
    progress = tmp_path/'RETAKE-PROGRESS.txt'
    progress.write_text('Моя незавершённая попытка',encoding='utf-8')
    with pytest.raises(ValueError,match='Перезапись запрещена'):
        write(tmp_path)
    assert progress.read_text(encoding='utf-8') == 'Моя незавершённая попытка'


def test_intake_handles_the_printed_conditions_without_titles_or_type_numbers():
    cases = {key: analyse(re.sub(r'^Типы?: [\d, ]+\. ', '', c['condition']), 'РК2')
             for key, c in CARDS.items()}
    assert all(a.candidates for a in cases.values())
    for key in ('E02','E11','E15','G25','G26','G29'):
        assert 'описание языка множеством' in {e.name for e in cases[key].features}
    for key in ('E04','E19','G07','G23'):
        assert 'PCRE2' in cases[key].solver_briefing()
    for key in ('E10','E12','G08','G24'):
        assert 'ноль шагов' in cases[key].solver_briefing()
        assert 'образец с переменной' not in {e.name for e in cases[key].asks}
    for key in ('G20','G21','G22'):
        assert cases[key].candidates[0].code == 'RK2-A' and cases[key].rk2_checks()
    for key in ('E01','G04','G05','G27'):
        assert 'построить МПА' in {e.name for e in cases[key].asks}
    for key in ('E11','G06','G19','G29'):
        asks = {e.name for e in cases[key].asks}
        assert 'построить КС-грамматику' in asks and 'КС-свойство' not in asks
    assert cases['G10'].candidates[0].code == 'RK2-C'
    assert 'реверс' not in {e.name for e in cases['G20'].features}
    assert 'реверс' in {e.name for e in cases['E18'].features}
    assert 'дизъюнкци' not in cases['G26'].solver_briefing()
    assert 'дизъюнкци' in cases['G25'].solver_briefing()
    assert 'растущим с p' in cases['G26'].solver_briefing()
    assert 'растущим с p' not in cases['G04'].solver_briefing()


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


@pytest.mark.parametrize('p',range(2,6))
def test_two_short_tails_admit_the_same_pump(p):
    m = 2*p+6
    language = from_predicate(lambda w: filtered_ticket(w), 'ab')
    x = 'a'*m + 'b'*(m-2)
    for suffix in ('b', 'bb'):
        for i in (0, 1, 2, 2*p):
            assert 'a'*(m-1+i) + 'b'*(m-3+i) + suffix in language
    assert defeats_dcfl(language, x, 'b', 'bb', p, powers=(0,2)).value is False


def test_strict_vs_weak_zero_exponent_is_a_real_semantic_difference():
    assert not ticket('aa')
    assert not ticket('aa',weak=True)  # G03 explicitly requires n>=1
    def weak_zero(w):
        return any(w[j:j+2]=='aa' and w[:j].count('a')<=n
                   for j in range(len(w)-1) for n in range(len(w)-j-1)
                   if w[j+2:j+2+n]=='b'*n)
    assert weak_zero('aa') and weak_zero('aaaa') and not weak_zero('aba')
    # The G03 witness really fails if the zero exponent is accidentally allowed.
    m=8; x='a'*m+'b'*(m-4); y='bb'; z='baa'+'b'*m
    language=from_predicate(lambda w:bool(re.fullmatch(r'a{2,}b+(?:aab+)?',w)) and weak_zero(w),'ab')
    assert defeats_dcfl(language,x,y,z,1,powers=(0,2)).value is False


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


@pytest.mark.parametrize('p',range(1,5))
def test_real_middle_factor_yu_pair(p):
    def middle(w):
        return bool(w) and any(set(w[n:len(w)-2*n])=={'a'}
                               for n in range((len(w)-1)//3+1))
    n=2*p+3
    x='b'*n+'a'+'b'*(2*n-1); y='b'; z='ba'+'b'*(6*n+2)
    result=defeats_dcfl(from_predicate(middle,'ab'),x,y,z,p,powers=(0,2))
    assert result.value is True,result


@pytest.mark.parametrize('p',range(1,5))
def test_split_occurrences_reduction_middle_symbol_yu_pair(p):
    n=2*p+3
    middle=lambda w:len(w)%2==1 and w[len(w)//2]=='d'
    x='c'*n+'d'+'c'*(n-1); y='c'; z='c'*(n+2)+'d'+'c'*(3*n+2)
    result=defeats_dcfl(from_predicate(middle,'cd'),x,y,z,p,powers=(0,2))
    assert result.value is True,result


def test_split_occurrences_coding_checks_all_possible_cuts():
    def cut_accepts(w):
        return any(occurrences(w[:j],'ab')==occurrences(w[j:],'ba') for j in range(len(w)+1))
    assert not cut_accepts('aba') and cut_accepts('abba')
    for w in iter_words('cd',9):
        if len(w)%2==0: continue
        encoded=''.join('ab' if x=='c' else 'abb' for x in w)+'a'
        assert cut_accepts(encoded)==(w[len(w)//2]=='d'),w


def test_completed_capture_expression_and_printed_grammar():
    pattern=re.search(r'`(\^[^`]+)`',CARDS['E04']['condition'])[1]
    expression=re.compile(pattern)
    assert 'S→b b | a a T a a b' in CARDS['E04']['solution']
    g=parse_cfg('S -> b b | a a T a a b\nT -> a T a | b'); normal=g.chomsky_normal_form()
    for w in iter_words('ab',10):
        m=re.fullmatch(r'(a*)b(a*)b',w)
        expected=bool(m) and m[1]==m[2] and len(m[1])!=1
        assert bool(expression.fullmatch(w))==expected,w
        assert cyk(g,w,normal)==expected,w


def subsequence_machine(parity=False):
    separator='#' if parity else 'c'
    transitions=[]
    def add(src,read,top,push,dst):
        transitions.append(Transition(src,read,(top,),tuple(push),dst))
    for top in ('a','b','Z₀'):
        for x in 'ab': add('p',x,top,(x,top),'p')
        add('p',separator,top,(top,),'r0')
    for e in range(2 if parity else 1):
        for top in ('a','b','Z₀'):
            for x in 'ab':
                nxt=e^(x=='b') if parity else 0
                add(f'r{e}',x,top,(top,),f'wait{x}{nxt}')
            if not parity or e==1: add(f'r{e}','$',top,(top,),'f')
        for x in 'ab':
            for y in 'ab':
                add(f'wait{x}{e}','',y,(),f'r{e}' if x==y else f'wait{x}{e}')
    return PDA('p',('Z₀',),tuple(transitions),frozenset({'f'}),'state')


@pytest.mark.parametrize('parity',[False,True])
def test_greedy_pda_and_buffering_against_subsequence_predicate(parity):
    machine=subsequence_machine(parity)
    assert machine.is_deterministic()
    separator='#' if parity else 'c'
    for raw in iter_words('abc',7):
        w=raw.replace('c',separator)
        if w.count(separator)!=1: expected=False
        else:
            left,right=w.split(separator)
            remaining=iter(left[::-1])
            expected=all(any(x==y for y in remaining) for x in right)
            expected=expected and (not parity or right.count('b')%2==1)
        assert machine.accepts(w+'$').value==expected,w


def test_pda_to_cfg_from_expanded_printed_transition_families():
    transitions=[]
    for line in CARDS['G19']['condition'].splitlines():
        parts=[p.strip() for p in line.strip('|').split('|')]
        if len(parts)!=5 or not parts[0].startswith('q'): continue
        source,read,top,target,push=parts
        for src in (('q₀','q₁','q₂') if source=='qᵢ' else (source,)):
            for x in (('A','Z₀') if top=='X' else (top,)):
                replacement=push.replace('X',x)
                tokens=() if replacement=='ε' else tuple(re.findall(r'Z₀|A',replacement))
                transitions.append(Transition(src,'' if read=='ε' else read,(x,),tokens,target))
    pda=PDA('q₀',('Z₀',),tuple(transitions),frozenset({'qf'}),'state')
    g=parse_cfg('S -> a S c | T\nT -> b T c | eps'); normal=g.chomsky_normal_form()
    for w in iter_words('abc',7):
        expected=bool(re.fullmatch(r'a*b*c*',w)) and w.count('a')+w.count('b')==w.count('c')
        assert pda.accepts(w).value==expected,w
        assert cyk(g,w,normal)==expected,w


def test_end_marker_dpda_for_ll_language_from_printed_families():
    transitions=[]
    pattern=r'([pqr]) —([abc$]),(X|A|Z₀)/(AX|X|ε|Z₀)→([pqrf])'
    for src,read,top,push,dst in re.findall(pattern,CARDS['G18']['solution']):
        for x in (('A','Z₀') if top=='X' else (top,)):
            replacement=push.replace('X',x)
            tokens=() if replacement=='ε' else tuple(re.findall(r'Z₀|A',replacement))
            transitions.append(Transition(src,read,(x,),tokens,dst))
    assert len(transitions)==10
    pda=PDA('p',('Z₀',),tuple(transitions),frozenset({'f'}),'state')
    assert pda.is_deterministic()
    for w in iter_words('abc',7):
        expected=(bool(re.fullmatch(r'a*b*',w)) and w.count('a')==w.count('b')
                  or bool(re.fullmatch(r'a*c',w)))
        assert pda.accepts(w+'$').value==expected,w


def test_visible_stack_construction_handles_types_and_empty_stack():
    transitions=[]
    for q in ('q0','q1'):
        for top in ('Z','A0','B0','A','B'):
            for x,symbol in (('a','A'),('b','B')):
                pushed=symbol+'0' if q=='q0' else symbol
                transitions.append(Transition(q,x,(top,),(pushed,top),'q1'))
            transitions.append(Transition(q,'x',(top,),(top,),q))
    for read,symbol in (('c','A'),('d','B')):
        for top in (symbol,symbol+'0'):
            transitions.append(Transition('q1',read,(top,),(),'q0' if top.endswith('0') else 'q1'))
    pda=PDA('q0',('Z',),tuple(transitions),frozenset({'q0'}),'state')
    assert pda.is_deterministic()
    def balanced(w):
        stack=[]
        for x in w:
            if x in 'ab': stack.append(x)
            elif x in 'cd':
                if not stack or stack.pop()!=('a' if x=='c' else 'b'): return False
        return not stack
    for w in iter_words('abcdx',5):
        assert pda.accepts(w).value==balanced(w),w


def test_srs_reported_universal_language_has_an_invariant_counterexample():
    rules=(('aab','ba'),('baa','ba'),('aa','ab'))
    assert not any(left in 'b' for left,_ in rules)
    assert all('a' in right for _,right in rules)
    for w in iter_words('ab',6):
        if 'a' not in w: continue
        for left,right in rules:
            for i in range(len(w)):
                if w.startswith(left,i):
                    assert 'a' in w[:i]+right+w[i+len(left):]
    # Thus a positive-a seed cannot reach bb, and the zero-a seed is fixed at b.
    assert 'a' not in 'bb' and 'bb'!='b'


def test_e10_constructive_reverse_path_replays_in_the_given_srs():
    rules = parse_srs('aab -> ba\nbaa -> ba\naa -> ab')
    for word in iter_words('ab', 8):
        if set(word) != {'a', 'b'}:
            continue
        w = word
        while w.endswith('a'):
            pos = w.rfind('b')
            prev = w[:pos] + 'aab' + w[pos+2:]
            assert w in rules.step(prev)
            w = prev
        while 'b' in w[:-1]:
            left, right = ('ab', 'aa') if 'ab' in w[:-1] else ('ba', 'aab')
            prev = w[:-1].replace(left, right, 1) + 'b'
            assert w in rules.step(prev)
            w = prev
        assert re.fullmatch('a+b', w)
    # A finite set of seeds may miss very long ancestors. This checks only
    # the forward inclusion, independently of the constructive paths above.
    reached = rules.closure(['a'*i+'b' for i in range(10)], max_len=10).words
    assert 'b' in reached and all(w == 'b' or set(w) == {'a','b'} for w in reached)


def test_e12_gap_saturation_equals_direct_rewriting_in_both_directions():
    limit = 14
    seeds = ['a'*i+'b'*(2*i) for i in range(limit//3+1)]
    reached = parse_srs('aa -> aaa\nb -> aba').closure(seeds, max_len=limit).words
    # Enumerate independently the outputs of the grammar then transducer.
    def extend(gaps, budget):
        if not gaps:
            yield ''
            return
        length = len(gaps[0])
        for extra in range(budget+1 if length >= 2 else 1):
            for rest in extend(gaps[1:], budget-extra):
                yield 'a'*(length+extra) + ('b' if len(gaps)>1 else '') + rest
    predicted = set()
    for seed in seeds:
        for images in product(('b', 'aba', 'aabaa'), repeat=seed.count('b')):
            base = 'a'*seed.count('a')+''.join(images)
            if len(base) <= limit:
                predicted.update(extend(base.split('b'), limit-len(base)))
    assert reached == predicted


@pytest.mark.parametrize('p', range(1, 5))
def test_e08_all_attribute_trees_and_pump_windows(p):
    @lru_cache(None)
    def values(w):
        result = set()
        half = len(w)//2
        if w.startswith('b') and len(w)%2 and w[half+1:] == 'b'*half:
            result.add(w[1:].count('b'))
        for i in range(1,len(w)):
            if w[i]=='b':
                for left in values(w[:i]):
                    result.update(left-right for right in values(w[i:]) if left>right)
        return result

    language = from_predicate(lambda w: bool(re.fullmatch('ba+b+a+b+', w) and values(w)), 'ab')
    n = 3*p+3
    word = 'b'+'a'*(n+1)+'b'*(n+2)+'a'*n+'b'*n
    assert defeats_cf(language, word, p, powers=(0,2)).value is True


@pytest.mark.parametrize('p', range(1, 6))
def test_e17_inverse_image_checks_every_marker_position(p):
    marker = 'bbaabbaabb'
    h = str.maketrans({'A':'a', 'B':'ba', 'X':marker, 'C':'b', 'D':'ab'})

    def inverse(w):
        if not re.fullmatch(r'A+B+XC+D+', w):
            return False
        image = w.translate(h)
        cuts = [i for i in range(len(image)) if image.startswith(marker,i)]
        assert len(cuts)==1
        u,v = image[:cuts[0]], image[cuts[0]+len(marker):]
        return u.count('a')==v.count('b') and occurrences(u,'aa')>occurrences(v,'bb')

    word = 'A'*(p+1)+'B'*p+'X'+'C'*p+'D'*(p+1)
    assert defeats_cf(from_predicate(inverse, 'ABXCD'), word, p, powers=(0,2)).value is True


def test_g20_closure_after_shift_and_printed_edges():
    g = parse_cfg('S -> a A | a B\nA -> C b\nB -> c\nC -> c | eps')
    states, edges = g.lr0_states()
    actual = [{str(item).replace(' ','') for item in state} for state in states]
    numbers = {}
    for line in code('G20').splitlines():
        name, items = line.split(': ')
        positions = {x.replace(' ','').replace('·','•') for x in items.split('; ')}
        numbers[name] = actual.index(positions)
    assert sorted(numbers.values()) == list(range(len(states)))
    arcs = re.findall(r'(I\d+) −(\w)→ (I\d+)', CARDS['G20']['solution'])
    assert {(numbers[i],x):numbers[j] for i,x,j in arcs} == edges
    assert {c.kind for c in g.lr0_conflicts()} == {'shift/reduce','reduce/reduce'}


def test_g21_every_nullable_position_and_cnf():
    original = parse_cfg('S -> A B A | eps\nA -> a | eps\nB -> b | eps')
    parts = {''.join(p.rhs) for p in original.remove_epsilon().productions if p.lhs=='S'}
    assert parts == {'ABA','BA','AA','AB','A','B'}
    cnf = parse_cfg(code('G21'))
    for rule in cnf.productions:
        assert cnf.start not in rule.rhs
        assert (len(rule.rhs)==2 and set(rule.rhs) <= cnf.nonterminals
                or len(rule.rhs)==1 and rule.rhs[0] in cnf.terminals
                or not rule.rhs and rule.lhs==cnf.start)
    for w in iter_words('ab',5):
        assert cyk(cnf,w,cnf) == bool(re.fullmatch('a?b?a?', w))


def test_g22_all_bases_keep_the_same_tail():
    g = parse_cfg(code('G22'))
    assert not g.left_recursive()
    normal = g.chomsky_normal_form()
    for w in iter_words('abcde',5):
        assert cyk(g,w,normal) == bool(re.fullmatch('c|(?:ca|e)?(?:ba|d)*b',w)), w


@pytest.mark.parametrize('p', range(1,5))
def test_new_pumping_pairs_and_srs_boundaries(p):
    def two_tests(w):
        return bool(re.fullmatch('a*b*c*',w)) and w.count('b') in (
            2*w.count('a')+1, w.count('c')+1)
    n = 2*p+3
    assert defeats_dcfl(from_predicate(two_tests,'abc'), 'a'*n+'b'*(2*n-1),
                        'bb','b'+'c'*(2*n-1),p,powers=(2,)).value is True
    srs = parse_srs('ab -> aabb')
    descendants = srs.closure(['a'*i+'b'*i+'c'*i for i in range(p+2)], max_len=4*(p+1)).words
    expected = {'a'*m+'b'*m+'c'*i for i in range(1,p+2)
                for m in range(i,2*(p+1)+1) if 2*m+i<=4*(p+1)} | {''}
    assert descendants == expected
    assert defeats_cf(from_predicate(descendants.__contains__, 'abc'),
                      'a'*(p+1)+'b'*(p+1)+'c'*(p+1),p,powers=(0,2)).value is True


def test_g26_prefix_reduction_when_zero_is_allowed():
    for w in iter_words('ab',10):
        v = 'ab'+w
        assert ticket(w) == any(v[i:i+2]=='aa' and v[i+2:].startswith('b'*v[:i].count('a'))
                                for i in range(len(v)-1))


def test_g27_printed_dpda_matches_independent_split_counts():
    transitions = []
    for line in code('G27').splitlines():
        states, _, dest, symbol, op = line.split()
        top, repl = op.split('/')
        for src in states.split(','):
            for mark in ('M','Z₀') if top=='X' else (top,):
                push = re.findall('Z₀|[MAC]', repl.replace('X',mark))
                assert ''.join(push) == repl.replace('X',mark).replace('ε','')
                transitions.append(Transition(src,symbol.rstrip(','),(mark,),tuple(push),dest))
    machine = PDA('q',('Z₀',),tuple(transitions),frozenset({'f'}),'state')
    assert machine.is_deterministic()
    for word in iter_words('abc#',6):
        m = re.fullmatch(r'([ab]*)#(b*)([ac]*)',word)
        expected = bool(m and occurrences(m[1],'ab') <= len(m[2])
                        and m[3].count('a') == m[3].count('c'))
        assert machine.accepts(word+'⊣').value == expected, word


def test_g28_signed_boundary_is_exact_including_overlaps():
    weight = lambda w: occurrences(w,'aa') - 2*occurrences(w,'bb')
    for w in iter_words('ab',9):
        for i in range(1,len(w)):
            assert weight(w) == weight(w[:i])+weight(w[i:])+weight(w[i-1:i+1])


@pytest.mark.parametrize('identifier,alphabet,expected', [
    ('G29','abcd',lambda w: bool(re.fullmatch('a*b*c*d*',w)) and
        w.count('a')+2*w.count('b')==w.count('c')+w.count('d')),
    ('G30','abc',lambda w: w.count('c')==1 and 'aa' not in w and
        w.split('c')[0][::-1].translate(str.maketrans('ab','ba'))==w.split('c')[1])
])
def test_new_printed_cfg_keys(identifier,alphabet,expected):
    g = parse_cfg(code(identifier))
    normal = g.chomsky_normal_form()
    for w in iter_words(alphabet,6):
        assert cyk(g,w,normal) == expected(w), w


def test_g31_lookahead_includes_following_symbols():
    prefixes = lambda suffix,k: {(a+suffix)[:k] for a in ('','a')}
    assert len(prefixes('ab',1))==1 and len(prefixes('ab',2))==2
    assert prefixes('ab',2) & prefixes('ac',2) == {'aa'}


def test_e16_allowing_empty_parts_matches_all_cuts():
    for w in iter_words('ab', 7):
        good = any(w[:i].count('a')==w[j:].count('a')
                   and ('b' in w[i:j] or re.fullmatch('b+a+', w[j:]))
                   for i in range(len(w)+1) for j in range(i,len(w)+1))
        assert good == ('b' in w)


def test_e19_and_g23_completed_captures():
    # These groups always complete before use. Native PCRE2 was also
    # checked independently, without a runtime dependency on its library.
    e19 = re.compile(re.search(r'`(\^[^`]+)`', CARDS['E19']['condition'])[1])
    last, whole = map(re.compile, re.findall(r'^\^.*\$$', CARDS['G23']['condition'], re.M))
    for w in iter_words('abc', 8):
        u, sep, v = w.partition('c')
        assert bool(last.fullmatch(w)) == bool(re.fullmatch('[ab]*(aca|bcb)',w))
        assert bool(whole.fullmatch(w)) == bool(sep and u and u==v)
        token = 'a' if u.endswith('a') else 'bb'
        assert bool(e19.fullmatch(w)) == bool(sep and re.fullmatch('(?:a|bb)+',u)
                                               and v==token+u)


def test_e20_comparison_in_every_subtree():
    @lru_cache(None)
    def values(w):
        result = {0} if w=='b' else set()
        if re.fullmatch('ba*ba*', w) and w[1:]==w[1:][::-1]:
            result.add(len(w)-2)
        for i,x in enumerate(w):
            if x=='a':
                result.update(l+1+r for l in values(w[:i]) for r in values(w[i+1:]) if l!=r)
        return result

    assert not values('bab') and values('babaab')=={3}
    for w in iter_words('ab', 9):
        assert values(w) <= {w.count('a')}
