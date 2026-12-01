"""Semantic and ordering checks for course presentation, not prose scoring."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json

import pytest

from tfl.pda import PDA, Transition
from tfl.words import iter_words
from tfl.diagrams import to_dot
from tools.present_pda import HEADERS, canonical, course_diagram, main, transition_table

ROOT = Path(__file__).resolve().parents[1]


def document():
    # Deliberately scrambled, with nondeterminism, epsilon, and unreachable state.
    return dict(kind='pda', states=['unreachable','later','s','early'], start='s',
                start_stack=['Z'], finals=['later'], accept_by='state', transitions=[
        dict(**{'from':'later','to':'later'},read='b',pop=['Z'],push=['Z']),
        dict(**{'from':'s','to':'later'},read='a',pop=['Z'],push=['A','Z']),
        dict(**{'from':'s','to':'early'},read=None,pop=['Z'],push=['Z']),
        dict(**{'from':'s','to':'later'},read='a',pop=['A'],push=['A','A']),
        dict(**{'from':'early','to':'later'},read='a',pop=['Z'],push=['Z']),
    ])


def test_bfs_order_input_then_top_bottom_last_and_unreachable_preserved():
    view = canonical(document())
    assert list(view.states) == ['s','early','later','unreachable']
    assert [(r.source,r.read,r.pop) for r in view.rows[:3]] == [
        ('s',None,('Z',)), ('s','a',('A',)), ('s','a',('Z',))]
    assert view.unreachable == ('unreachable',)
    assert len(view.rows) == len(document()['transitions'])


def test_file_order_does_not_change_table_or_bfs_names():
    original = document()
    other = deepcopy(original)
    other['states'].reverse()
    other['transitions'].reverse()
    assert transition_table(canonical(original)) == transition_table(canonical(other))


def test_lexical_top_order_uses_displayed_names_with_two_digit_indices():
    data = universal_document()
    symbols = [f'symbol{i:02}' for i in range(11)] + ['Z']
    data['transitions'] = [dict(**{'from': 's', 'to': 'f'}, read='a',
                                 pop=[top], push=[top]) for top in symbols]
    view = canonical(data)
    tops = [view.stack[row.pop[0]] for row in view.rows]
    assert tops == sorted(tops, key=lambda top: (top == 'Z₀', top))
    assert tops[:3] == ['A₁', 'A₁₀', 'A₁₁']
    assert tops[-1] == 'Z₀'
    data['transitions'].reverse()
    assert transition_table(canonical(data)) == transition_table(view)


def test_table_headers_and_bijective_disjoint_alphabets():
    assert HEADERS == ('Состояние', 'Входной сигнал', 'Вершина стека',
                       'Новое состояние', 'Обновление стека')
    view = canonical(document())
    assert len(set(view.states.values())) == len(view.states)
    assert len(set(view.stack.values())) == len(view.stack)
    assert not set(view.states.values()) & set(view.stack.values())
    assert not (set(view.states.values()) | set(view.stack.values())) & {'a','b'}
    assert view.stack['Z'] == 'Z₀'
    table = transition_table(view)
    assert '| '+' | '.join(HEADERS)+' |' in table
    assert 'допуск по конечному состоянию' in table


def test_generated_tables_preserve_machine_languages_after_renaming():
    for name in ('task1','task2'):
        data = json.loads((ROOT/f'tests/fixtures/seminar_dpda/{name}.json').read_text(encoding='utf-8'))
        view = canonical(data)
        original = PDA(data['start'],tuple(data['start_stack']),tuple(
            Transition(t['from'],t['read'] or '',tuple(t['pop']),tuple(t['push']),t['to'])
            for t in data['transitions']),frozenset(data['finals']),'state')
        renamed = PDA(view.states[data['start']],tuple(view.stack[s] for s in view.initial),tuple(
            Transition(view.states[r.source],r.read or '',tuple(view.stack[s] for s in r.pop),
                       tuple(view.stack[s] for s in r.push),view.states[r.target])
            for r in view.rows),frozenset(view.states[s] for s in view.finals),'state')
        assert renamed.is_deterministic() == original.is_deterministic()
        for word in iter_words('abcd' if name == 'task1' else 'ab',6):
            assert renamed.accepts(word).value == original.accepts(word).value


def universal_document():
    return dict(kind='pda', states=['s','f'], start='s', start_stack=['Z'],
                finals=['f'],accept_by='state',transitions=[
        dict(**{'from':'s','to':'f'},read='a',pop=[top],push=['A',top]) for top in ['A','Z']])


def test_universal_label_is_exact_complete_family_and_table_is_concrete():
    data = universal_document()
    view = canonical(data)
    graph = course_diagram(view)
    assert graph.edges == (('q₀','q₁','a, ∀/A₁ ∀'),)
    expanded = Counter((r.source,r.target,r.read,r.pop,r.push) for r in view.rows)
    assert expanded == Counter(('s','f','a',(top,),('A',top)) for top in ['A','Z'])
    assert len(transition_table(view).splitlines()) == 6


def test_partial_or_duplicate_family_is_never_an_unrestricted_universal():
    data = universal_document()
    data['transitions'].pop()
    assert all('∀' not in e[2] for e in course_diagram(canonical(data)).edges)
    data = universal_document()
    data['transitions'].append(deepcopy(data['transitions'][0]))
    graph = course_diagram(canonical(data))
    assert len(graph.edges) == 3
    assert all('∀' not in e[2] for e in graph.edges)


def test_multi_symbol_pop_is_not_lost_and_empty_stack_final_circles_are_absent():
    data = universal_document()
    data.update(accept_by='empty')
    data['transitions'] = [dict(**{'from':'s','to':'f'},read='b',pop=['A','Z'],push=[])]
    graph = course_diagram(canonical(data))
    assert graph.edges == (('q₀','q₁','b, A₁ Z₀/ε'),)
    assert graph.finals == ()


def test_cli_table_roundtrip_and_explicit_bottom_validation(tmp_path):
    data = universal_document()
    source, table, dot = (tmp_path/name for name in ('model.json','table.md','model.dot'))
    source.write_text(json.dumps(data),encoding='utf-8')
    assert main([str(source),'--table',str(table),'--save-dot',str(dot)]) == 0
    assert table.read_text(encoding='utf-8') == transition_table(canonical(data))
    assert '∀/' in dot.read_text(encoding='utf-8')
    assert main([str(source),'--bottom','absent']) == 2
    with pytest.raises(ValueError):
        canonical(dict(kind='graph',states=['s'],transitions=[]))


def test_naive_and_deterministic_constructions_have_the_same_language():
    data = json.loads((ROOT/'evals/diagrams/pda-naive-blocks.json').read_text(encoding='utf-8'))
    machine = PDA(data['start'],tuple(data['start_stack']),tuple(
        Transition(t['from'],t['read'] or '',tuple(t['pop']),tuple(t['push']),t['to'])
        for t in data['transitions']),frozenset(data['finals']),'state')
    assert not machine.is_deterministic()
    graph = course_diagram(canonical(data))
    assert any('∀/∀' in label for _,_,label in graph.edges)
    import re
    for word in iter_words('abcd',6):
        expected = re.fullmatch('a*b*c*d*',word) is not None and word.count('a')==word.count('c')
        assert machine.accepts(word).value == expected


def test_grammar_criticism_identifies_an_actual_conflict():
    from tfl.cfg import parse_cfg
    grammar = parse_cfg('S -> S d | A\nA -> a A c | B\nB -> b B | eps')
    assert not grammar.is_ll1()
    assert any(c.kind == 'shift/reduce' and 'сдвиг по b' in c.options
               and any('B → •' == option for option in c.options)
               for c in grammar.lr0_conflicts())


def test_math_font_option_preserves_unicode_labels_and_escapes_font_name():
    graph = course_diagram(canonical(universal_document()))
    dot = to_dot(graph,font='Cambria Math')
    assert 'fontname="Cambria Math"' in dot
    assert '∀/A₁ ∀' in dot and 'q₀' in dot and 'Z₀' in dot
    injected = to_dot(graph,font='odd"; injected=true; //')
    assert 'fontname="odd\\"; injected=true; //"' in injected
    with pytest.raises(ValueError):
        to_dot(graph,font='')
