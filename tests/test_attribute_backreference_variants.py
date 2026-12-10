"""The seminar uses PCRE2; other models below are separate engine regressions.

The numeric grammar faithfully encodes string attributes by (v, p), where
v is a binary word value (a=0, b=1), and p=2**length. This avoids changing
the integer-only attribute evaluator just for one seminar example.
"""

import re

from tfl.attr import Node, parse_attr_grammar
from tfl.extre import exact_matches, parse_extended, validate
from tfl.words import iter_words


# aa+ is written aaa* because the portable expression parser uses star only.
EXPRESSION = r'((aaa*)\2b\1bb)*'

PREVIOUS_CAPTURE_GRAMMAR = '''R -> Q ; Q.hp := 1, Q.hv := 0
Q -> B Q ; B.hp := Q0.hp, B.hv := Q0.hv, Q1.hp := B.p, Q1.hv := B.v
Q -> eps
B -> A b C b b ; C.p == B.hp, C.v == B.hv, B.p := 8 * A.p * C.p, B.v := 4 * C.p + 4 * C.v + 3
A -> a a A ; A0.p := 4 * A1.p
A -> a a a a ; A.p := 16
C -> a C ; C0.p := 2 * C1.p, C0.v := C1.v
C -> b C ; C0.p := 2 * C1.p, C0.v := C1.p + C1.v
C -> eps ; C.p := 1, C.v := 0'''

SNAPSHOT_GRAMMAR = '''S -> B S
S -> eps
B -> A b A b b b ; A1.n == A2.n
A -> a a A ; A0.n := A1.n + 1
A -> a a a a ; A.n := 2'''


def previous_capture_matches(word):
    """Independent token-level execution with old closed captures retained.

    Group2 must read at least two a's; its reference then reads that exact
    string. Group1 is updated only after the remaining b, ref1, bb tokens.
    Unset group1 is explicitly interpreted as eps in this convention.
    """
    todo = [(0, '')]
    seen = set()
    while todo:
        position, previous = todo.pop()
        if position == len(word):
            return True
        if (position, previous) in seen:
            continue
        seen.add((position, previous))
        end = position
        while end < len(word) and word[end] == 'a':
            end += 1
        for capture_end in range(position + 2, end + 1):
            capture2 = word[position:capture_end]
            at = capture_end
            if not word.startswith(capture2, at):
                continue
            at += len(capture2)
            for token in ('b', previous, 'bb'):
                if not word.startswith(token, at):
                    break
                at += len(token)
            else:
                todo.append((at, word[position:at]))
    return False


def capture_tree(grammar, blocks):
    """Build specified derivations; long words need not enumerate all parses."""
    def node(symbol, children=()):
        rhs = tuple(child.symbol for child in children)
        rule = next(rule for rule in grammar.rules_for(symbol) if rule.rhs == rhs)
        return Node(symbol, rule, tuple(children))

    def unary(half):
        if half == 2:
            return node('A', [Node('a') for _ in range(4)])
        return node('A', [Node('a'), Node('a'), unary(half - 1)])

    def text(word):
        if not word:
            return node('C')
        return node('C', [Node(word[0]), text(word[1:])])

    suffix = node('Q')
    for half, repeated in reversed(blocks):
        block = node('B', [unary(half), Node('b'), text(repeated), Node('b'), Node('b')])
        suffix = node('Q', [block, suffix])
    return node('R', [suffix])


def test_seminar_pcre2_self_reference_without_initialising_branch_has_only_epsilon():
    node = parse_extended(EXPRESSION)
    assert validate(node).value is False
    assert validate(node, stateful=True).value is True
    grammar = parse_attr_grammar('S -> eps')
    for word in iter_words('ab', 6):
        assert exact_matches(node, word, stateful=True) == (word == '')
        assert grammar.accepts(word).value == (word == '')
    for word in ('aaaabbb', 'aaaabaaaabbb', 'aaaabbb' * 2):
        assert exact_matches(node, word, stateful=True) is False
    # A legitimate initialising alternative must enable later self-references.
    initialised = parse_extended(r'(a|b\1)*')
    for word in ('a', 'aba', 'ababbaa'):
        assert exact_matches(initialised, word, stateful=True) is True


def test_previous_closed_capture_string_attributes_via_injective_encoding():
    grammar = parse_attr_grammar(PREVIOUS_CAPTURE_GRAMMAR)
    for word in iter_words('ab', 7):
        assert grammar.accepts(word).value == previous_capture_matches(word), word
    first = 'aaaabbb'
    second = 'aaaa' + 'b' + first + 'bb'
    third = 'aaaaaa' + 'b' + second + 'bb'
    blocks = [(2, ''), (2, first), (3, second)]
    tree = capture_tree(grammar, blocks)
    assert tree.word == first + second + third
    assert previous_capture_matches(tree.word) is True
    evaluation = grammar.evaluate(tree)
    assert evaluation.ok
    for branch in tree.walk():
        if branch.symbol in {'B', 'C'}:
            expected_value = int(branch.word.replace('a', '0').replace('b', '1') or '0', 2)
            assert evaluation.values[id(branch), 'p'] == 2 ** len(branch.word)
            assert evaluation.values[id(branch), 'v'] == expected_value
    wrong_repeat = capture_tree(grammar, [(2, ''), (2, '')])
    assert wrong_repeat.word == first * 2
    assert grammar.evaluate(wrong_repeat).ok is False
    assert previous_capture_matches(wrong_repeat.word) is False
    # Equal length is insufficient: changing one captured letter must fail.
    changed = 'b' + first[1:]
    wrong_content = capture_tree(grammar, [(2, ''), (2, changed)])
    assert grammar.evaluate(wrong_content).ok is False


def test_open_snapshot_variant_has_local_equal_unary_blocks():
    grammar = parse_attr_grammar(SNAPSHOT_GRAMMAR)
    pattern = re.compile(r'(?:(a{4}(?:aa)*)b\1bbb)*')
    words = list(iter_words('ab', 5))
    for first in (2, 3):
        for second in (2, 3):
            blocks = ['a' * (2 * n) + 'b' + 'a' * (2 * n) + 'bbb'
                      for n in (first, second)]
            words.extend((blocks[0], ''.join(blocks)))
            words.append('a' * (2 * first) + 'b' + 'a' * (2 * second) + 'bbb')
    for word in words:
        assert grammar.accepts(word).value == bool(pattern.fullmatch(word)), word
