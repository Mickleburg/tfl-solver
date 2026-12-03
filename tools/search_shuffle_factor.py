"""Try L = A shuffle B for a user-specified finite language B.

Construct the maximal possible A, then compare the complete languages.
This is one search direction, not a universal decomposition optimizer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ''}:
    sys.path.insert(0,str(ROOT))

from tfl.automata import DFA
from tfl.composition import BudgetExceeded, compile_document, compare, load_json, parse_machine
from tfl.shuffle_factor import finite_shuffle_quotient


def document(dfa):
    dfa = dfa.relabel()
    return dict(kind='dfa',alphabet=sorted(dfa.alphabet),states=sorted(dfa.states),
                start=dfa.start,finals=sorted(dfa.finals),transitions=[
                    dict(**{'from':q,'to':r},symbol=c) for (q,c),r in sorted(dfa.delta.items())])


def finite_factor(words,alphabet):
    prefixes={'':0};edges={};finals=set()
    for word in words:
        for i,c in enumerate(word):
            prefix=word[:i+1]
            if prefix not in prefixes:prefixes[prefix]=len(prefixes)
            edges[prefixes[word[:i]],c]=prefixes[prefix]
        finals.add(prefixes[word])
    return DFA(frozenset(alphabet),0,frozenset(finals),edges).minimize().relabel()


def search(source,words,*,max_states=10000,max_pairs=100000):
    words=tuple(words)
    if any(c is None or len(targets)>1 for (q,c),targets in source.edges.items()):
        raise ValueError('source must be a deterministic automaton without epsilon transitions')
    base=DFA(frozenset(source.alphabet),source.start,source.finals,
             {key:next(iter(targets)) for key,targets in source.edges.items() if targets})
    a=finite_shuffle_quotient(base,words,max_states=max_states).minimize()
    b=finite_factor(words,source.alphabet)
    answer=dict(schema_version=1,alphabet=list(source.alphabet),
                arguments=dict(A=document(a),B=document(b)),
                formula=dict(op='shuffle',args=[dict(ref='A'),dict(ref='B')]))
    candidate,operations=compile_document(answer,max_states=max_states)
    result=dict(scope='prescribed finite shuffle factor',
                sum_states=len(a.states)+len(b.states),max_states=max(len(a.states),len(b.states)),
                primitive_sizes=[len(a.states),len(b.states)],operations=operations,
                exact=compare(source,candidate,max_pairs=max_pairs))
    return answer,result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--factor',required=True,action='append',help='a word of finite B; repeat for a union')
    parser.add_argument('--out',type=Path,help='write the answer only after exact equivalence')
    parser.add_argument('--max-states',type=int,default=10000)
    parser.add_argument('--max-pairs',type=int,default=100000)
    args=parser.parse_args(argv)
    try:
        raw,_=load_json(args.source.read_text(encoding='utf-8-sig'))
        source=parse_machine(raw)
        answer,result=search(source,args.factor,max_states=args.max_states,max_pairs=args.max_pairs)
        if args.out and result['exact']['equivalent']:
            args.out.write_text(json.dumps(answer,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
        print(json.dumps(result,indent=2,ensure_ascii=False))
        return 0 if result['exact']['equivalent'] else 1
    except BudgetExceeded as error:
        print(json.dumps(dict(status='unknown',reason=str(error))))
        return 2
    except (ValueError,TypeError,KeyError,OSError) as error:
        print(str(error),file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
