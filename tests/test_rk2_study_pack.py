"""Check the mathematics actually printed in the portable RK2 handout.

Finite word checks are regression evidence, not proofs of language classes.
Negative proofs and the general LL/Yu arguments are also reviewed in prose.
"""
from collections import deque
from pathlib import Path
import re

import pytest

from tfl.approx import intersect
from tfl.attr import parse_attr_grammar
from tfl.automata import DFA
from tfl.cfg import parse_cfg
from tfl.lang import from_predicate
from tfl.parse import cyk
from tfl.pda import PDA, Transition
from tfl.pump import defeats_cf, defeats_dcfl
from tfl.words import iter_words
from tools.check_task_answer import check_document, check_github_syntax

PACK = Path(__file__).resolve().parents[1] / 'study/rk2-2026'
TEXT = (PACK / 'TASKS.md').read_text(encoding='utf-8')
CARDS = {match[1]: match[0] for match in re.finditer(
    r'(?ms)^## Задача (R\d\d)\..*?(?=^## Задача |\Z)', TEXT)}


def blocks(number):
    return re.findall(r'```text\n(.*?)\n```', CARDS[f'R{number:02}'], re.S)


def machine(number):
    """Reconstruct the PDA from its public table, not a separate ideal model."""
    text = CARDS[f'R{number:02}']
    header = re.search(r'Начало (q[₀-₉]+); конечные состояния: ([^.]+)\.', text)
    transitions = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.strip('|').split('|')]
        if len(parts) != 5 or not parts[0].startswith('q'):
            continue
        source, read, top, target, push = parts
        transitions.append(Transition(source, '' if read == 'ε' else read,
                                      (top,), () if push == 'ε' else tuple(push.split()), target))
    assert transitions and header, number
    return PDA(header[1], ('Z₀',), tuple(transitions),
               frozenset(header[2].split(', ')), 'state')


def accepts_grammar(text, alphabet, length, predicate):
    grammar = parse_cfg(text)
    cnf = grammar.chomsky_normal_form()
    for word in iter_words(alphabet, length):
        assert cyk(grammar, word, cnf) == predicate(word), word


def mirror(word):
    if word.count('c') != 1 or set(word) - set('abc'):
        return False
    left, right = word.split('c')
    return any(left.startswith('a' * n) and right == left[n:][::-1] + 'b' * n
               for n in range(len(left) + 1))


def nested(word):
    for size in range(len(word) // 2 + 1):
        outer = word[:size]
        if set(outer) - set('ac') or (size and word[-size:] != outer[::-1]):
            continue
        middle = word[size:len(word) - size]
        match = re.fullmatch(r'(a*)c(b*)', middle)
        if match and len(match[1]) == len(match[2]):
            return True
    return False


def palindrome_inside(word):
    for n in range(len(word) + 1):
        if not word.startswith('a' * n) or (n and not word.endswith('b' * n)):
            continue
        middle = word[n:len(word) - n]
        if (len(middle) % 2 == 0 and not set(middle) - set('ac')
                and middle == middle[::-1]):
            return True
    return False


def unequal(word):
    match = re.fullmatch(r'(a*)(b*)(c*)', word)
    return bool(match) and len({len(part) for part in match.groups()}) > 1


def alternative_equal(word):
    match = re.fullmatch(r'(a*)(b*)(c*)d', word)
    return bool(match) and (len(match[1]) == len(match[2]) or len(match[2]) == len(match[3]))


def balanced(word):
    height = 0
    for char in word:
        height += (char == '(') - (char == ')')
        if height < 0:
            return False
    return height == 0


def test_pack_has_exactly_the_small_portable_contract_and_all_types():
    assert {path.name for path in PACK.iterdir() if path.is_file()} == {
        'README.md', 'CONTEXT.md', 'TASKS.md', 'START-PROMPT.md', 'PROGRESS.md'}
    assert set(CARDS) == {f'R{n:02}' for n in range(1, 25)}
    assert not check_document(TEXT)
    assert not check_github_syntax(TEXT)
    types = set()
    for card in CARDS.values():
        types.update(map(int, re.search(r'Типы: ([\d, ]+)\.', card)[1].split(', ')))
    assert types == set(range(1, 13))
    readme = (PACK / 'README.md').read_text(encoding='utf-8')
    for number in range(1, 25):
        # R11–R15 and R16–R19 are explicitly expanded by the route too.
        assert f'R{number:02}' in readme
    for path in PACK.glob('*.md'):
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'[A-Za-z]:[\\/]|Co-authored-by|yruloki', text)
        for label, target in re.findall(r'\[([^\]]+)\]\(([^)]+)\)', text):
            if not target.startswith(('https:', '#')):
                assert (path.parent / target).resolve().is_file(), (path, label, target)


@pytest.mark.parametrize('number,alphabet,length,predicate,deterministic', [
    (1, 'ab', 8, lambda w: bool(re.fullmatch(r'a*b*', w)) and w.count('a') == w.count('b'), False),
    (2, 'abc', 7, nested, False),
    (4, 'ab', 8, lambda w: bool(re.fullmatch(r'a*b*', w)) and 2 * w.count('a') == w.count('b'), False),
    (16, 'abcd', 6, lambda w: bool(re.fullmatch(r'a*b*c*d*', w)) and w.count('a') == w.count('c'), True),
    (18, 'abc', 7, mirror, True),
    (20, '()x', 7, balanced, True),
])
def test_printed_pda_tables(number, alphabet, length, predicate, deterministic):
    pda = machine(number)
    assert pda.is_deterministic() == deterministic
    for word in iter_words(alphabet, length):
        result = pda.accepts(word)
        assert result.value == predicate(word), (number, word, result)


@pytest.mark.parametrize('number,alphabet,length,predicate', [
    (3, 'abc', 7, palindrome_inside),
    (4, 'ab', 8, lambda w: bool(re.fullmatch(r'a*b*', w)) and 2 * w.count('a') == w.count('b')),
    (13, 'ab', 8, lambda w: bool(re.fullmatch(r'a+ba+', w)) and w.count('a') == 2 * w.index('b')),
    (17, 'abc', 7, unequal),
    (18, 'abc', 7, mirror),
    (19, 'abcd', 6, alternative_equal),
])
def test_printed_cfg_keys(number, alphabet, length, predicate):
    accepts_grammar(blocks(number)[-1], alphabet, length, predicate)


def test_first_follow_and_ll2():
    grammar = parse_cfg(blocks(5)[0])
    assert grammar.nullable() == {'A'}
    assert grammar.first_k()['A'] == {('a',), ()}
    assert grammar.first_k()['S'] == {('a',), ('b',), ('c',)}
    assert grammar.follow_k()['A'] == {('b',), ('c',)}
    assert grammar.is_ll1()
    grammar = parse_cfg(blocks(6)[0])
    assert not grammar.is_ll1()
    alternatives = [p.rhs for p in grammar.productions if p.lhs == 'S']
    choices = [grammar.first_of(rhs, 2) for rhs in alternatives]
    assert choices == [{('a', 'b')}, {('a', 'c')}]
    assert choices[0].isdisjoint(choices[1])


@pytest.mark.parametrize('number,conflict', [(7, False), (8, True)])
def test_every_printed_position_and_edge(number, conflict):
    grammar = parse_cfg(blocks(number)[0])
    states, edges = grammar.lr0_states()
    printed = dict((int(n), set(items.split('; '))) for n, items in re.findall(
        r'^I(\d+): (.+)$', blocks(number)[1], re.M))
    assert printed == {i: set(map(str, state)) for i, state in enumerate(states)}
    printed_edges = {(int(i), symbol): int(j) for i, symbol, j in re.findall(
        r'^\| I(\d+) \| (\S+) \| I(\d+) \|$', CARDS[f'R{number:02}'], re.M)}
    assert printed_edges == edges
    assert bool(grammar.lr0_conflicts()) == conflict


def test_chomsky_form_preserves_nullable_middle_and_empty_word():
    original, printed = map(parse_cfg, blocks(9))
    for production in printed.productions:
        left, right = production.lhs, production.rhs
        assert (len(right) == 2 and all(s in printed.nonterminals for s in right)
                or len(right) == 1 and right[0] in printed.terminals
                or not right and left == printed.start), (left, right)
        assert printed.start not in right
    original_cnf = original.chomsky_normal_form()
    for word in iter_words('abc', 7):
        assert cyk(printed, word, printed) == cyk(original, word, original_cnf), word
    assert cyk(printed, '', printed)
    assert cyk(printed, 'ab', printed)


def test_indirect_left_recursion_eliminated_without_language_change():
    original, printed = map(parse_cfg, blocks(10))
    # No nullable-prefix cycle, including indirect recursion.
    nullable = printed.nullable()
    left_edges = {nt: set() for nt in printed.nonterminals}
    for production in printed.productions:
        for symbol in production.rhs:
            if symbol in printed.nonterminals:
                left_edges[production.lhs].add(symbol)
            if symbol not in nullable:
                break
    for nt in left_edges:
        pending, seen = list(left_edges[nt]), set()
        while pending:
            item = pending.pop()
            assert item != nt
            if item not in seen:
                seen.add(item)
                pending.extend(left_edges[item])
    old_cnf, new_cnf = original.chomsky_normal_form(), printed.chomsky_normal_form()
    for word in iter_words('abcd', 6):
        assert cyk(original, word, old_cnf) == cyk(printed, word, new_cnf), word


def test_rewriting_reaches_exactly_the_claimed_small_terminal_words():
    rules = []
    for line in blocks(14)[0].splitlines():
        left, rights = line.split('→')
        rules.extend((left.replace(' ', ''), right.replace(' ', ''))
                     for right in rights.split('|'))
    pending, seen, terminal = deque(['S']), {'S'}, set()
    while pending:
        word = pending.popleft()
        assert word.count('a') == word.count('B') + word.count('b')
        assert word.count('a') == word.count('C') + word.count('c')
        if not set(word) - set('abc'):
            terminal.add(word)
        for left, right in rules:
            for pos in range(len(word) - len(left) + 1):
                if word.startswith(left, pos):
                    new = word[:pos] + right + word[pos + len(left):]
                    if len(new) <= 12 and new not in seen:
                        seen.add(new)
                        pending.append(new)
    assert terminal == {'a' * n + 'b' * n + 'c' * n for n in range(1, 5)}


@pytest.mark.parametrize('number,alphabet,predicate', [
    (15, 'ab', lambda w: bool(re.fullmatch(r'a+b+', w)) and w.count('b') == w.count('a') ** 2),
    (21, 'ab', lambda w: w.count('a') == w.count('b')),
    (23, 'abc', lambda w: bool(re.fullmatch(r'a*b*c*', w)) and w.count('a') + w.count('b') == w.count('c')),
])
def test_printed_attribute_grammars(number, alphabet, predicate):
    grammar = parse_attr_grammar(blocks(number)[-1])
    for word in iter_words(alphabet, 6):
        assert grammar.accepts(word).value == predicate(word), word


def test_maximum_run_attributes_including_join_boundary():
    grammar = parse_attr_grammar(blocks(24)[-1])
    skeleton = parse_cfg('S -> b S S | a S a | a')
    cnf = skeleton.chomsky_normal_form()
    for word in iter_words('ab', 8):
        longest = max(map(len, re.findall(r'b+', word)), default=0)
        expected = cyk(skeleton, word, cnf) and 2 * longest <= word.count('a')
        assert grammar.accepts(word).value == expected, word


@pytest.mark.parametrize('p', [1, 2, 3])
def test_negative_witnesses_against_all_small_pumping_splits(p):
    triple = from_predicate(lambda w: bool(re.fullmatch(r'a*b*c*', w))
                            and w.count('a') == w.count('b') == w.count('c'), 'abc')
    assert defeats_cf(triple, 'a' * p + 'b' * p + 'c' * p, p, powers=(2,)).value is True
    copied = from_predicate(lambda w: len(w) % 2 == 0 and w[:len(w) // 2] == w[len(w) // 2:], 'ab')
    assert defeats_cf(copied, ('a' * p + 'b' * (2 * p)) * 2, p, powers=(2,)).value is True
    quadratic = from_predicate(
        lambda w: bool(re.fullmatch(r'a+b+', w)) and w.count('b') == w.count('a') ** 2, 'ab')
    assert defeats_cf(quadratic, 'a' * p + 'b' * (p * p), p, powers=(0, 2)).value is True
    n = 2 * p + 3
    language = from_predicate(alternative_equal, 'abcd')
    assert defeats_dcfl(language, 'a' * n + 'b' * (n - 2), 'bbd',
                        'b' + 'c' * (n - 1) + 'd', p, powers=(2,)).value is True


def test_regular_intersection_key_against_general_product_construction():
    original = parse_cfg('S -> a S b | eps')
    dfa = DFA(frozenset('ab'), 0, frozenset({0}),
              {(0, 'a'): 1, (1, 'a'): 0, (0, 'b'): 0, (1, 'b'): 1})
    product = intersect(original, dfa)
    printed = parse_cfg(blocks(22)[0])
    product_cnf, printed_cnf = product.chomsky_normal_form(), printed.chomsky_normal_form()
    for word in iter_words('ab', 8):
        expected = bool(re.fullmatch(r'a*b*', word)) and word.count('a') == word.count('b') and word.count('a') % 2 == 0
        assert cyk(product, word, product_cnf) == expected, word
        assert cyk(printed, word, printed_cnf) == expected, word
