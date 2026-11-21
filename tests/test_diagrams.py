from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from tfl.automata import DFA, NFA
from tfl.diagrams import Diagram, from_automaton, from_document, main, render, to_dot
from tfl.pda import PDA, Transition

ROOT = Path(__file__).resolve().parents[1]
DOT = os.environ.get("TFL_GRAPHVIZ_DOT") or shutil.which("dot")


def prototype():
    data = json.loads((ROOT / "evals/diagrams/pda.json").read_text(encoding="utf-8"))
    transitions = tuple(Transition(e['from'], e['read'] or '', tuple(e['pop']),
                                   tuple(e['push']), e['to']) for e in data['transitions'])
    return PDA(data['start'], tuple(data['start_stack']), transitions,
               frozenset(data['finals']), data['accept_by'])


def test_long_label_pda_model_recognizes_equal_counts():
    pda = prototype()
    for a in range(6):
        for b in range(6):
            verdict = pda.accepts('a' * a + 'b' * b)
            assert verdict.value is (a == b)


def test_pda_labels_preserve_stack_order_and_acceptance_mode():
    machine = prototype()
    graph = from_automaton(machine)
    assert len(graph.edges) == len(machine.transitions)
    assert ('pop', 'pop', 'b, counter_A counter_B counter_C → ε') in graph.edges
    assert 'initial stack: bottom; top first' in graph.title
    assert graph.finals == ('accept',)
    empty = from_automaton(replace(machine, accept_by='empty'))
    assert empty.finals == ()
    assert 'doublecircle' not in to_dot(empty)


def test_nfa_preserves_epsilon_parallel_and_unreachable_states():
    nfa = NFA(frozenset('ab'), 's', frozenset({'f', 'isolated'}),
              {('s', 'a'): frozenset({'s', 'f'}), ('s', 'b'): frozenset({'f'})},
              {'s': frozenset({'f'})})
    graph = from_automaton(nfa)
    assert len(graph.edges) == 4
    assert ('s', 'f', 'ε') in graph.edges
    assert 'isolated' in graph.states
    dot = to_dot(graph)
    assert dot.count('n2 -> n0') == 1  # grouped a, b and epsilon
    assert '<BR ALIGN="LEFT"/>' in dot


def test_dfa_keeps_names_and_both_directions():
    dfa = DFA(frozenset('a'), 'first', frozenset({'second'}),
              {('first', 'a'): 'second', ('second', 'a'): 'first'})
    assert set(from_automaton(dfa).edges) == {
        ('first', 'second', 'a'), ('second', 'first', 'a')}


def test_html_escape_and_generated_ids_prevent_dot_injection():
    graph = Diagram(('q"<&', 'x'), (('q"<&', 'x', '\\N < & " >'),), 'q"<&')
    dot = to_dot(graph)
    assert 'label=<q&quot;&lt;&amp;>' in dot
    assert 'label=<\\N &lt; &amp; &quot; &gt;>' in dot
    assert 'entry -> n0;' in dot
    assert to_dot(graph) == dot


@pytest.mark.parametrize('graph', [
    lambda: Diagram(('a', 'a'), ()),
    lambda: Diagram(('a',), (('a', 'b', 'x'),)),
    lambda: Diagram(('a',), (), start='b'),
    lambda: Diagram(('a',), (), finals=('b',)),
])
def test_invalid_graphs_are_rejected(graph):
    with pytest.raises(ValueError):
        graph()


def test_missing_renderer_and_cli_errors(tmp_path):
    path = tmp_path / 'out.png'
    with pytest.raises(FileNotFoundError, match='Graphviz'):
        render('digraph {}', path, dot='nonexistent-tfl-dot-renderer')
    assert not path.exists()
    assert main([str(tmp_path / 'absent.json'), str(path)]) == 2


def test_generic_graph_supports_distinct_tree_occurrences():
    graph = from_document({'kind':'graph', 'states':['S','a1','a2'], 'transitions':[
        {'from':'S','to':'a1'}, {'from':'S','to':'a2'}]})
    assert not graph.automaton
    assert 'shape=box' in to_dot(graph, rankdir='TB')
    assert 'entry' not in to_dot(graph)


@pytest.mark.skipif(not DOT, reason='optional Graphviz dot is not installed')
@pytest.mark.parametrize('name', ['pda', 'fa'])
def test_real_graphviz_renders_png_and_preserves_svg_labels(tmp_path, name):
    document = json.loads((ROOT / f'evals/diagrams/{name}.json').read_text(encoding='utf-8'))
    graph = from_document(document)
    dot = to_dot(graph)
    png, svg = tmp_path / 'out.png', tmp_path / 'out.svg'
    assert render(dot, png, dot=DOT) == ''
    assert png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    assert render(dot, svg, dot=DOT) == ''
    root = ET.fromstring(svg.read_bytes())
    texts = ' '.join(root.itertext())
    for state in graph.states:
        assert state in texts
    for _, _, label in graph.edges:
        for token in label.split():
            assert token in texts
