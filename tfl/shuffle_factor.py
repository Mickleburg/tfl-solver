"""A maximal shuffle factor for a prescribed nonempty finite language.

This builds candidates, not an unrestricted decomposition optimizer. Exact
comparison of the resulting shuffle with the source is still required.
"""
from __future__ import annotations

from .automata import DFA
from .composition import BudgetExceeded


def finite_shuffle_quotient(source: DFA, words, *, max_states: int = 10000) -> DFA:
    """Return all u such that every shuffle(u,v), for every v in words, is in L.

    S_i stores source states after u with the first i letters of v inserted
    at all possible positions. Reading c updates S_i to delta(S_i,c) union
    delta(S'_{i-1},v_i). Acceptance requires every final S_i to lie in F.
    Any factor A0 with A0 shuffle words = L is contained in this quotient.
    Thus a failed exact comparison excludes the prescribed finite right
    factor, but says nothing about a different right factor.
    """
    if type(max_states) is not int or max_states < 1:
        raise ValueError('max_states must be positive')
    words = tuple(sorted(set(words)))
    if not words or any(not isinstance(word, str) for word in words):
        raise ValueError('a nonempty finite list of words is required')
    alphabet = tuple(sorted(source.alphabet))
    if any(c not in source.alphabet for word in words for c in word):
        raise ValueError('factor word outside the source alphabet')
    base = source.complete().relabel()
    n = len(base.states)
    matrix = tuple(tuple(base.delta[q,c] for c in alphabet) for q in range(n))
    encoded = tuple(tuple(alphabet.index(c) for c in word) for word in words)
    finalmask = sum(1 << q for q in base.finals)
    deadmask = sum(1 << q for q in base.states - base.coreachable())

    def image(bits, col):
        out = 0
        while bits:
            bit = bits & -bits
            bits ^= bit
            out |= 1 << matrix[bit.bit_length()-1][col]
        return out

    initial = []
    for word in encoded:
        arr = [1 << base.start]
        for col in word:
            arr.append(image(arr[-1], col))
        initial.append(tuple(arr))
    start = tuple(initial)
    if any(arr[-1] & deadmask for arr in start):
        return DFA(base.alphabet, 0, frozenset(), {})
    order, numbers = [start], {start: 0}
    edges, finals = {}, set()
    for state in order:
        q = numbers[state]
        if all(not arr[-1] & ~finalmask for arr in state):
            finals.add(q)
        for col, letter in enumerate(alphabet):
            target = []
            for arr, word in zip(state, encoded):
                new = [image(arr[0], col)]
                for i, inserted in enumerate(word):
                    new.append(image(arr[i+1], col) | image(new[-1], inserted))
                target.append(tuple(new))
            if any(arr[-1] & deadmask for arr in target):
                continue  # An irreparable rejecting placement exists.
            target = tuple(target)
            if target not in numbers:
                if len(order) >= max_states:
                    raise BudgetExceeded('Finite shuffle quotient state budget')
                numbers[target] = len(order)
                order.append(target)
            edges[q,letter] = numbers[target]
    return DFA(base.alphabet, 0, frozenset(finals), edges)
