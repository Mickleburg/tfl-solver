"""Regression models for block counting and a detectable mirror centre.

The exhaustive checks are finite safeguards; the general invariants and
determinism arguments belong to the corresponding seminar knowledge note.
"""

import json
from itertools import product
from pathlib import Path
import re

import pytest

from tfl.pda import PDA, Transition


FIXTURES = Path(__file__).parent / "fixtures" / "seminar_dpda"


def load_machine(name: str) -> PDA:
    data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return PDA(
        start=data["start"],
        start_stack=tuple(data["start_stack"]),
        transitions=tuple(
            Transition(row["from"], row["read"] or "", tuple(row["pop"]),
                       tuple(row["push"]), row["to"])
            for row in data["transitions"]
        ),
        accepting=frozenset(data["finals"]),
        accept_by=data["accept_by"],
    )


def block_predicate(word: str) -> bool:
    return re.fullmatch(r"a*b*c*d*", word) is not None and word.count("a") == word.count("c")


def mirror_predicate(word: str) -> bool:
    for r in range(1, len(word) // 6 + 1):
        remainder = len(word) - 6 * r
        if remainder >= 2 and remainder % 2 == 0:
            n = remainder // 2
            if word == "abb" * r + "a" * n + "b" * n + "bba" * r:
                return True
    return False


@pytest.mark.parametrize("name", ["task1", "task2"])
def test_models_are_real_time_and_deterministic(name):
    machine = load_machine(name)
    assert machine.accept_by == "state"
    assert machine.is_deterministic(), machine.nondeterminism()
    assert all(transition.read for transition in machine.transitions)


@pytest.mark.parametrize("name,alphabet,max_length,predicate", [
    ("task1", "abcd", 6, block_predicate),
    ("task2", "ab", 13, mirror_predicate),
])
def test_models_match_independent_predicates(name, alphabet, max_length, predicate):
    machine = load_machine(name)
    for length in range(max_length + 1):
        for letters in product(alphabet, repeat=length):
            word = "".join(letters)
            result = machine.accepts(word)
            assert result.value is not None, (word, result.reason)
            assert result.value == predicate(word), word


def test_block_machine_positive_grid_including_empty_blocks():
    machine = load_machine("task1")
    for k, m, n in product(range(9), repeat=3):
        word = "a" * k + "b" * m + "c" * k + "d" * n
        assert block_predicate(word)
        assert machine.accepts(word).value is True, (k, m, n)


def test_mirror_machine_positive_grid_including_one_letter_centre():
    machine = load_machine("task2")
    for r, n in product(range(1, 9), repeat=2):
        word = "abb" * r + "a" * n + "b" * n + "bba" * r
        assert mirror_predicate(word)
        assert machine.accepts(word).value is True, (r, n)


@pytest.mark.parametrize("word", ["a", "c", "ad", "abcdc", "bac", "acb", "abccd"])
def test_block_machine_rejects_unmatched_counts_and_wrong_order(word):
    assert not block_predicate(word)
    assert load_machine("task1").accepts(word).value is False


@pytest.mark.parametrize("word", ["", "ab", "abb", "abbbba", "abbabbb", "abbabbbaa"])
def test_mirror_machine_rejects_empty_centre_and_incomplete_or_extra_input(word):
    assert not mirror_predicate(word)
    assert load_machine("task2").accepts(word).value is False


def test_mirror_machine_rejects_independent_counter_mismatches():
    machine = load_machine("task2")
    for r, n in product(range(1, 5), repeat=2):
        for word in (
            "abb" * r + "a" * n + "b" * (n + 1) + "bba" * r,
            "abb" * r + "a" * n + "b" * n + "bba" * (r + 1),
        ):
            assert not mirror_predicate(word)
            assert machine.accepts(word).value is False, word
