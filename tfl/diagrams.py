"""Readable Graphviz diagrams; Python stdlib only, optional external dot renderer.

Rendering never invents transitions or proves the language of an automaton.
The JSON interface uses explicit states and transitions; see docs/DIAGRAMS.md.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import textwrap


@dataclass(frozen=True)
class Diagram:
    states: tuple[str, ...]
    edges: tuple[tuple[str, str, str], ...]
    start: str | None = None
    finals: tuple[str, ...] = ()
    title: str = ""
    automaton: bool = True

    def __post_init__(self):
        if not self.states or any(not isinstance(s, str) for s in self.states):
            raise ValueError("states must be a nonempty list of strings")
        if len(set(self.states)) != len(self.states):
            raise ValueError("duplicate states")
        known = set(self.states)
        if self.start is not None and self.start not in known:
            raise ValueError("unknown start state")
        if not set(self.finals) <= known:
            raise ValueError("unknown final state")
        for source, target, label in self.edges:
            if source not in known or target not in known or not isinstance(label, str):
                raise ValueError("invalid edge")


def from_document(data: dict) -> Diagram:
    """Small explicit interchange format; stack chains are lists, top first."""
    if not isinstance(data, dict):
        raise ValueError("diagram must be an object")
    if not isinstance(data.get("states"), list) or not isinstance(data.get("transitions"), list):
        raise ValueError("states and transitions must be lists")
    if not isinstance(data.get("finals", []), list) or not isinstance(data.get("title", ""), str):
        raise ValueError("finals must be a list; title must be a string")
    kind = data["kind"]
    if kind not in {"fa", "pda", "graph"}:
        raise ValueError("kind must be fa, pda or graph")
    edges = []
    title = data.get("title", "")
    if kind == "pda":
        mode = data["accept_by"]
        if mode not in {"empty", "state", "both"}:
            raise ValueError("invalid acceptance mode")
        title += ("\n" if title else "") + (
            f"accept: {mode}; initial stack: {_chain(data['start_stack'])}; top first"
        )
    for edge in data["transitions"]:
        if not isinstance(edge, dict):
            raise ValueError("transition must be an object")
        if kind == "pda":
            read = edge["read"]
            if read is not None and not isinstance(read, str):
                raise ValueError("read must be a string or null")
            label = f"{read or 'ε'}, {_chain(edge['pop'])} → {_chain(edge['push'])}"
        elif kind == "fa":
            symbol = edge["symbol"]
            if symbol is not None and not isinstance(symbol, str):
                raise ValueError("symbol must be a string or null")
            label = symbol if symbol is not None else "ε"
        else:
            label = edge.get("label", "")
        edges.append((edge["from"], edge["to"], label))
    finals = tuple(data.get("finals", ()))
    if kind == "pda" and data["accept_by"] == "empty":
        # Final control states are irrelevant to empty-stack acceptance.
        finals = ()
    if kind == "pda" and data["accept_by"] != "empty" and not finals:
        raise ValueError("state/both acceptance requires finals")
    return Diagram(tuple(data["states"]), tuple(edges),
                   data["start"] if kind != "graph" else None,
                   finals, title, kind != "graph")


def _chain(symbols) -> str:
    if not isinstance(symbols, (list, tuple)) or any(
        not isinstance(s, str) or not s for s in symbols
    ):
        raise ValueError("stack chains must be lists of nonempty symbols, top first")
    return " ".join(symbols) or "ε"


def from_automaton(machine, *, title: str = "") -> Diagram:
    """Adapt existing DFA/NFA/PDA without changing their recognition semantics."""
    from tfl.automata import DFA, NFA
    from tfl.pda import PDA

    if not isinstance(machine, (DFA, NFA, PDA)):
        raise TypeError("expected DFA, NFA or PDA")
    states = sorted(machine.states, key=lambda s: (str(s), repr(s)))
    names = {state: str(state) for state in states}
    if len(set(names.values())) != len(states):
        raise ValueError("distinct states have identical display names")
    edges = []
    if isinstance(machine, PDA):
        for t in machine.transitions:
            edges.append((names[t.source], names[t.target],
                          f"{t.read or 'ε'}, {_chain(t.pop)} → {_chain(t.push)}"))
        finals = () if machine.accept_by == "empty" else tuple(map(names.get, machine.accepting))
        title += ("\n" if title else "") + (
            f"accept: {machine.accept_by}; initial stack: {_chain(machine.start_stack)}; top first"
        )
    else:
        finals = tuple(names[s] for s in machine.finals)
        for (source, symbol), targets in machine.delta.items():
            if isinstance(machine, DFA):
                targets = (targets,)
            edges.extend((names[source], names[target], symbol) for target in targets)
        if isinstance(machine, NFA):
            edges.extend((names[s], names[t], "ε")
                         for s, targets in machine.eps.items() for t in targets)
    return Diagram(tuple(names.values()), tuple(edges), names[machine.start], finals, title)


def _label(text: str, width: int) -> str:
    # HTML labels avoid DOT escape sequences (\N etc.) in user symbols.
    rows = []
    for line in text.splitlines() or [""]:
        rows.extend(textwrap.wrap(line, width=width, break_long_words=False,
                                  break_on_hyphens=False) or [""])
    return "<" + '<BR ALIGN="LEFT"/>'.join(escape(row, quote=True) for row in rows) + ">"


def to_dot(diagram: Diagram, *, rankdir: str = "LR", label_width: int = 42,
           font: str = "Arial") -> str:
    if rankdir not in {"LR", "TB"} or label_width < 12:
        raise ValueError("use rankdir LR/TB and label_width >= 12")
    if not isinstance(font, str) or not font:
        raise ValueError("font must be a nonempty name")
    font_name = json.dumps(font, ensure_ascii=False)
    names = {s: f"n{i}" for i, s in enumerate(diagram.states)}
    lines = ["digraph diagram {", f"  rankdir={rankdir};",
             '  graph [bgcolor="white", pad="0.3", nodesep="0.65", ranksep="1.0",',
             f'         splines=true, concentrate=false, dpi=160, fontname={font_name}, fontsize=13];',
             f'  node [fontname={font_name}, fontsize=13, margin="0.12", color="#263238"];',
             f'  edge [fontname={font_name}, fontsize=11, color="#37474f", arrowsize=0.8];']
    if diagram.title:
        lines.append(f"  label={_label(diagram.title, 90)}; labelloc=t;")
    for state, name in names.items():
        shape = ("doublecircle" if state in diagram.finals else "circle") if diagram.automaton else "box"
        lines.append(f"  {name} [shape={shape}, label={_label(state, label_width)}];")
    if diagram.start is not None:
        lines.extend(['  entry [shape=point, label="", width=0.08];',
                      f"  entry -> {names[diagram.start]};"])
    grouped = defaultdict(list)
    for source, target, label in diagram.edges:
        # Keep one row per transition, including duplicates; never merge semantics.
        grouped[source, target].append(label)
    for (source, target), labels in sorted(grouped.items()):
        label = _label("\n".join(sorted(labels)), label_width)
        lines.append(f"  {names[source]} -> {names[target]} [label={label}];")
    return "\n".join([*lines, "}", ""])


def render(dot_source: str, output: Path, *, dot: str = "dot", timeout: float = 30) -> str:
    """Render trusted, code-made DOT; return warnings for visual review.

    For model/user input use from_document -> to_dot, not arbitrary DOT text:
    Graphviz HTML labels can reference external image files.
    """
    output = Path(output)
    fmt = output.suffix.lower().lstrip(".")
    if fmt == "dot":
        output.write_text(dot_source, encoding="utf-8")
        return ""
    if fmt not in {"png", "svg"}:
        raise ValueError("output must be .dot, .png or .svg")
    executable = shutil.which(dot)
    if executable is None:
        raise FileNotFoundError("Graphviz dot not found; install Graphviz or save .dot first")
    result = subprocess.run([executable, f"-T{fmt}"], input=dot_source.encode("utf-8"),
                            capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))
    if fmt == "png" and not result.stdout.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("renderer did not produce PNG")
    output.write_bytes(result.stdout)
    return result.stderr.decode("utf-8", errors="replace")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON diagram")
    parser.add_argument("output", type=Path, help=".png, .svg or .dot")
    parser.add_argument("--dot", default="dot", help="Graphviz executable")
    parser.add_argument("--rankdir", choices=("LR", "TB"), default="LR")
    parser.add_argument("--label-width", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        warnings = render(to_dot(from_document(data), rankdir=args.rankdir,
                                 label_width=args.label_width), args.output, dot=args.dot)
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}")
        return 2
    if warnings:
        print(warnings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
