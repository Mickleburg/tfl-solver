"""Canonical course tables and figures from explicit PDA transitions.

Presentation only: state/stack renaming is bijective, no transition is added.
The existing tfl.diagrams interchange format and simulator remain unchanged.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from html import escape
import json
import os
from pathlib import Path
import sys

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tfl.diagrams import Diagram, from_document, render, to_dot

SUBSCRIPTS = str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')
HEADERS = ('Состояние', 'Входной сигнал', 'Вершина стека',
           'Новое состояние', 'Обновление стека')
COURSE_FONT = 'Cambria Math' if os.name == 'nt' else 'DejaVu Sans'


def sub(number):
    return str(number).translate(SUBSCRIPTS)


@dataclass(frozen=True)
class Row:
    source: str
    read: str | None
    pop: tuple[str, ...]
    target: str
    push: tuple[str, ...]


@dataclass
class Presentation:
    rows: tuple[Row, ...]
    states: dict[str, str]
    stack: dict[str, str]
    bottom: str | None
    initial: tuple[str, ...]
    finals: tuple[str, ...]
    mode: str
    title: str
    unreachable: tuple[str, ...]


def canonical(data: dict, *, bottom: str | None = None) -> Presentation:
    """BFS states, then input (epsilon first), then top (bottom last).

    BFS tie-breaking uses sorted outgoing transitions, not input file order.
    Unreachable states are retained after BFS in lexical order.
    """
    from_document(data)  # Validate the same model consumed by the renderer.
    if data['kind'] != 'pda':
        raise ValueError('Canonical PDA presentation requires kind=pda')
    rows = tuple(Row(t['from'], t['read'] or None, tuple(t['pop']),
                     t['to'], tuple(t['push'])) for t in data['transitions'])
    symbols = set(data['start_stack'])
    for row in rows:
        symbols.update(row.pop)
        symbols.update(row.push)
    if bottom is None:
        bottom = data.get('stack_bottom')
    if bottom is None and data['start_stack']:
        bottom = data['start_stack'][-1]
    if bottom is not None and bottom not in symbols:
        raise ValueError('Stack bottom must be an existing stack symbol')
    def signal(value):
        return (value is not None, value or '')
    def chain(value):
        return tuple((s == bottom, s) for s in value)
    outgoing = defaultdict(list)
    for row in rows:
        outgoing[row.source].append(row)
    order, seen, todo = [], {data['start']}, deque([data['start']])
    while todo:
        state = todo.popleft()
        order.append(state)
        for row in sorted(outgoing[state], key=lambda r: (signal(r.read), chain(r.pop), r.target, r.push)):
            if row.target not in seen:
                seen.add(row.target)
                todo.append(row.target)
    unreachable = tuple(sorted(set(data['states']) - seen))
    order.extend(unreachable)
    positions = {state: i for i,state in enumerate(order)}
    # Keep the presentation alphabets disjoint, even for unusual input signals.
    used = {r.read for r in rows if r.read}
    state_names = {}
    n = 0
    for state in order:
        while 'q'+sub(n) in used:
            n += 1
        state_names[state] = 'q'+sub(n)
        used.add('q'+sub(n))
        n += 1
    stack_names = {}
    n = 1
    for symbol in sorted(symbols - {bottom}):
        while 'A'+sub(n) in used:
            n += 1
        stack_names[symbol] = 'A'+sub(n)
        used.add('A'+sub(n))
        n += 1
    if bottom is not None:
        if 'Z₀' in used:
            raise ValueError('Input signal Z₀ conflicts with course bottom notation')
        stack_names[bottom] = 'Z₀'
    # Sort the symbols the reader sees, not the pre-renaming identifiers.
    # In lexical order A₁₀ precedes A₂, unlike numeric index order.
    def displayed_chain(value):
        return tuple((s == bottom, stack_names[s]) for s in value)
    rows = tuple(sorted(rows, key=lambda r: (positions[r.source], signal(r.read),
                        displayed_chain(r.pop), positions[r.target], displayed_chain(r.push))))
    return Presentation(rows, state_names, stack_names, bottom,
                        tuple(data['start_stack']), tuple(data.get('finals', [])),
                        data['accept_by'], data.get('title', ''), unreachable)


def stack_text(chain, names):
    return ' '.join(names[s] for s in chain) or 'ε'


def metadata(view):
    modes = {'state':'допуск по конечному состоянию', 'empty':'допуск по пустому стеку',
             'both':'допуск по конечному состоянию и пустому стеку'}
    return (modes[view.mode]+'; начальный стек: '+stack_text(view.initial, view.stack)
            +'; вершина стека слева')


def transition_table(view: Presentation) -> str:
    def cell(value):
        return escape(value, quote=False).replace('|', '&#124;').replace('\n', '<br>')
    lines = [metadata(view), '', '| '+' | '.join(HEADERS)+' |', '| '+' | '.join(['---']*5)+' |']
    for row in view.rows:
        values = (view.states[row.source], row.read or 'ε', stack_text(row.pop,view.stack),
                  view.states[row.target], stack_text(row.push,view.stack))
        lines.append('| '+' | '.join(map(cell, values))+' |')
    if view.unreachable:
        lines.extend(['', 'Недостижимые состояния сохранены: '+', '.join(view.states[s] for s in view.unreachable)+'.'])
    return '\n'.join(lines)+'\n'


def course_diagram(view: Presentation) -> Diagram:
    """Fold only complete, duplicate-free families of top-independent actions.

    The concrete table always retains every row, including duplicate edges.
    A partial family must not be presented as an unrestricted universal.
    """
    groups = defaultdict(list)
    for row in view.rows:
        template = None
        if len(row.pop) == 1:
            if not row.push:
                template = ('pop', ())
            elif row.push[-1] == row.pop[0]:
                template = ('keep', row.push[:-1])
        key = (row.source, row.target, row.read, template)
        groups[key].append(row)
    edges = []
    alphabet = set(view.stack)
    for (source, target, read, template), rows in groups.items():
        if (template is not None and len(rows) == len(alphabet)
                and {r.pop[0] for r in rows} == alphabet):
            action = ('ε' if template[0] == 'pop' else
                      ' '.join([*(view.stack[s] for s in template[1]), '∀']))
            labels = [f'{read or "ε"}, ∀/{action}']
        else:
            labels = [f'{r.read or "ε"}, {stack_text(r.pop,view.stack)}/{stack_text(r.push,view.stack)}' for r in rows]
        edges.extend((view.states[source], view.states[target], label) for label in labels)
    title = (view.title+'\n' if view.title else '')+metadata(view)
    finals = () if view.mode == 'empty' else tuple(view.states[s] for s in view.finals)
    return Diagram(tuple(view.states.values()), tuple(edges), next(iter(view.states.values())), finals, title)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--table', type=Path)
    parser.add_argument('--png', type=Path)
    parser.add_argument('--save-dot', type=Path)
    parser.add_argument('--dot', default='dot')
    parser.add_argument('--bottom')
    parser.add_argument('--font', default=COURSE_FONT)
    parser.add_argument('--rankdir', choices=('LR','TB'), default='LR')
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding='utf-8-sig'))
        view = canonical(data, bottom=args.bottom)
        table = transition_table(view)
        if args.table:
            args.table.write_text(table, encoding='utf-8')
        elif not args.png and not args.save_dot:
            print(table)
        if args.png or args.save_dot:
            dot = to_dot(course_diagram(view), rankdir=args.rankdir, font=args.font)
            if args.save_dot:
                args.save_dot.write_text(dot, encoding='utf-8')
            if args.png:
                warning = render(dot,args.png,dot=args.dot)
                if warning:
                    print(warning)
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print('ERROR: '+str(exc))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
