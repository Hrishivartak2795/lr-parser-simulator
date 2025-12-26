# -*- coding: utf-8 -*-
# LR Parser Simulator — Streamlit + OpenAI + True CLR(1)/LALR(1)
# Radios fixed • Chat memory • Per-state radios for explain
# ---------------------------------------------------------------------------

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Set, Tuple, Iterable, Optional, Any
from collections import defaultdict, deque
import csv
import io
import os
import re

import streamlit as st

# =============================
# OpenAI (with chat memory)
# =============================
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

def openai_chat_with_history(system: str,
                             history: List[Dict[str,str]],
                             user_msg: str,
                             temperature: float = 0.2,
                             max_tokens: int = 512) -> str:
    """
    Send a chat with prior history (memory).
    history is a list of {"role": "user"/"assistant", "content": "..."}.
    """
    if not OPENAI_API_KEY:
        return "[Config error] OPENAI_API_KEY is not set."
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        messages = [{"role": "system", "content": system}]
        # keep last ~8 turns to stay concise
        if history:
            for m in history[-16:]:
                messages.append({"role": m["role"], "content": m["content"]})
        messages.append({"role": "user", "content": user_msg})
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            temperature=float(temperature),
            max_tokens=max_tokens,
            messages=messages,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        return f"[OpenAI error] {e}"

# =============================
# Core data structures
# =============================
@dataclass(frozen=True)
class Production:
    head: str
    body: Tuple[str, ...]  # empty tuple = ε
    def __str__(self):
        body_str = " ".join(self.body) if self.body else "ε"
        return f"{self.head} → {body_str}"

@dataclass(frozen=True)
class ItemLR0:
    prod: Production
    dot: int
    def __str__(self):
        body = list(self.prod.body)
        body.insert(self.dot, "·")
        return f"[{self.prod.head} → {' '.join(body) if body else '·'}]"

@dataclass(frozen=True)
class ItemLR1:
    prod: Production
    dot: int
    la: Tuple[str, ...]
    def core(self):
        return (self.prod, self.dot)
    def __str__(self):
        body = list(self.prod.body)
        body.insert(self.dot, "·")
        la = ",".join(self.la) if self.la else "∅"
        return f"[{self.prod.head} → {' '.join(body) if body else '·'}, {la}]"

@dataclass
class Grammar:
    terminals: Set[str]
    nonterminals: Set[str]
    start: str
    prods: List[Production]

    @staticmethod
    def from_text(text: str) -> "Grammar":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith('#')]
        nts: Set[str] = set()
        ts: Set[str] = set()
        start: Optional[str] = None
        prod_lines: List[str] = []
        for ln in lines:
            if ln.startswith('NT:'):
                nts.update(ln[3:].strip().split())
            elif ln.startswith('T:'):
                ts.update(ln[2:].strip().split())
            elif ln.startswith('S:'):
                start = ln[2:].strip()
            else:
                prod_lines.append(ln)
        if start is None:
            raise ValueError("Start symbol (S:) not specified")
        if start not in nts:
            nts.add(start)
        prods: List[Production] = []
        for pl in prod_lines:
            if '->' not in pl:
                raise ValueError(f"Bad production line: {pl}")
            head, rhs = [x.strip() for x in pl.split('->', 1)]
            if head not in nts:
                nts.add(head)
            for alt in rhs.split('|'):
                syms = alt.strip().split()
                if len(syms) == 1 and syms[0] in ('ε', 'epsilon', 'EPS'):
                    body: Tuple[str, ...] = tuple()
                else:
                    body = tuple(syms)
                    for s in body:
                        if s not in nts and s not in ts and s != 'ε':
                            if s and (s[0].islower() or not s[0].isalpha()):
                                ts.add(s)
                            else:
                                nts.add(s)
                prods.append(Production(head, body))
        return Grammar(terminals=ts, nonterminals=nts, start=start, prods=prods)

    def augment(self) -> "Grammar":
        new_start = self.start + "'"
        while new_start in self.nonterminals:
            new_start += "'"
        aug_prod = Production(new_start, (self.start,))
        return Grammar(
            terminals=set(self.terminals),
            nonterminals=set(self.nonterminals) | {new_start},
            start=new_start,
            prods=[aug_prod] + list(self.prods),
        )

# =============================
# FIRST & FOLLOW
# =============================
EPS = 'ε'
END = '$'

def compute_first_sets(G: Grammar) -> Dict[str, Set[str]]:
    FIRST: Dict[str, Set[str]] = {X: set() for X in (G.nonterminals | G.terminals | {END})}
    for t in G.terminals:
        FIRST[t].add(t)
    FIRST[END].add(END)
    changed = True
    while changed:
        changed = False
        for p in G.prods:
            X = p.head
            if len(p.body) == 0:
                if EPS not in FIRST[X]:
                    FIRST[X].add(EPS); changed = True
                continue
            nullable_prefix = True
            for Y in p.body:
                before = len(FIRST[X])
                FIRST[X].update(FIRST[Y] - {EPS})
                if EPS not in FIRST[Y]:
                    nullable_prefix = False
                    break
                if len(FIRST[X]) != before:
                    changed = True
            if nullable_prefix and EPS not in FIRST[X]:
                FIRST[X].add(EPS); changed = True
    return FIRST

def first_of_seq(FIRST: Dict[str, Set[str]], seq: Iterable[str]) -> Set[str]:
    out: Set[str] = set()
    nullable_prefix = True
    for Y in seq:
        out.update(FIRST.get(Y, set()) - {EPS})
        if EPS not in FIRST.get(Y, set()):
            nullable_prefix = False
            break
    if nullable_prefix:
        out.add(EPS)
    return out

def compute_follow_sets(G: Grammar, FIRST: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
    FOLLOW = {A: set() for A in G.nonterminals}
    FOLLOW[G.start].add(END)
    changed = True
    while changed:
        changed = False
        for p in G.prods:
            trailer = set(FOLLOW[p.head])
            for Y in reversed(p.body):
                if Y in G.nonterminals:
                    before = len(FOLLOW[Y])
                    FOLLOW[Y].update(trailer)
                    if len(FOLLOW[Y]) != before:
                        changed = True
                    if EPS in FIRST[Y]:
                        trailer.update(FIRST[Y] - {EPS})
                    else:
                        trailer = set(FIRST[Y])
                else:
                    trailer = set(FIRST[Y])
    return FOLLOW

def first_seq_with_eps(FIRST: Dict[str, Set[str]], seq: Iterable[str]) -> Set[str]:
    return first_of_seq(FIRST, seq)

# =============================
# Stable ordering
# =============================
def build_symbol_order(G: Grammar) -> Dict[str, int]:
    order: Dict[str, int] = {}
    k = 0
    for p in G.prods:
        if p.head not in order:
            order[p.head] = k; k += 1
        for s in p.body:
            if s not in order:
                order[s] = k; k += 1
    if END not in order:
        order[END] = 10**9
    return order

def prod_order_map(G: Grammar) -> Dict[Production, int]:
    return {p: i for i, p in enumerate(G.prods)}

def item_sort_key_factory(G: Grammar):
    PORD = prod_order_map(G)
    def _key(it):
        base = (PORD.get(it.prod, 10**9), it.prod.head, it.dot, it.prod.body)
        if hasattr(it, "la"):
            return base + (tuple(it.la),)
        return base
    return _key

# =============================
# LR(0)
# =============================
def closure_lr0(G: Grammar, I: Set[ItemLR0]) -> Set[ItemLR0]:
    I = set(I)
    added = True
    while added:
        added = False
        for it in list(I):
            if it.dot < len(it.prod.body):
                X = it.prod.body[it.dot]
                if X in G.nonterminals:
                    for p in G.prods:
                        if p.head == X:
                            new_item = ItemLR0(p, 0)
                            if new_item not in I:
                                I.add(new_item); added = True
    return I

def goto_lr0(G: Grammar, I: Set[ItemLR0], X: str) -> Set[ItemLR0]:
    J = {ItemLR0(it.prod, it.dot + 1) for it in I if it.dot < len(it.prod.body) and it.prod.body[it.dot] == X}
    return closure_lr0(G, J)

def canonical_collection_lr0(G: Grammar, sym_order: Dict[str, int]) -> Tuple[List[Set[ItemLR0]], Dict[Tuple[int, str], int]]:
    start_prod = G.prods[0]
    I0 = closure_lr0(G, {ItemLR0(start_prod, 0)})
    C: List[Set[ItemLR0]] = [I0]
    transitions: Dict[Tuple[int, str], int] = {}
    work = deque([0])
    while work:
        i = work.popleft()
        symbols = set()
        for it in C[i]:
            if it.dot < len(it.prod.body):
                symbols.add(it.prod.body[it.dot])
        for X in sorted(symbols, key=lambda s: sym_order.get(s, 10**9)):
            J = goto_lr0(G, C[i], X)
            if not J: continue
            try:
                j = next(idx for idx, s in enumerate(C) if s == J)
            except StopIteration:
                C.append(J); j = len(C) - 1; work.append(j)
            transitions[(i, X)] = j
    return C, transitions

# =============================
# CLR(1) (full LR(1)) + LALR(1)
# =============================
def closure_lr1(G: Grammar, I: Set[ItemLR1], FIRST: Dict[str, Set[str]]) -> Set[ItemLR1]:
    I = set(I)
    changed = True
    while changed:
        changed = False
        add_map: Dict[Tuple[Production, int], Set[str]] = defaultdict(set)
        for it in I:
            if it.dot < len(it.prod.body):
                X = it.prod.body[it.dot]
                if X in G.nonterminals:
                    beta = it.prod.body[it.dot+1:]
                    lookaheads: Set[str] = set()
                    for a in it.la:
                        seq = beta + (a,)
                        f = first_seq_with_eps(FIRST, seq)
                        lookaheads |= (f - {EPS})
                        if EPS in f:
                            lookaheads.add(END)
                    if not lookaheads:
                        lookaheads = set(it.la)
                    for p in G.prods:
                        if p.head == X:
                            add_map[(p, 0)].update(lookaheads)
        if add_map:
            merged: Dict[Tuple[Production,int], Set[str]] = defaultdict(set)
            for itm in I:
                merged[(itm.prod, itm.dot)].update(itm.la)
            for (p, d), las in add_map.items():
                merged[(p, d)].update(las)
            I2: Set[ItemLR1] = set(ItemLR1(prod=k[0], dot=k[1], la=tuple(sorted(v))) for k, v in merged.items())
            if I2 != I:
                I = I2; changed = True
    return I

def goto_lr1(G: Grammar, I: Set[ItemLR1], X: str, FIRST: Dict[str, Set[str]]) -> Set[ItemLR1]:
    J = {
        ItemLR1(it.prod, it.dot + 1, it.la)
        for it in I
        if it.dot < len(it.prod.body) and it.prod.body[it.dot] == X
    }
    if not J:
        return set()
    return closure_lr1(G, J, FIRST)

def canonical_collection_lr1(G: Grammar, FIRST: Dict[str, Set[str]], sym_order: Dict[str, int]) -> Tuple[List[Set[ItemLR1]], Dict[Tuple[int, str], int]]:
    start_prod = G.prods[0]
    I0 = closure_lr1(G, {ItemLR1(start_prod, 0, (END,))}, FIRST)
    C: List[Set[ItemLR1]] = [I0]
    trans: Dict[Tuple[int, str], int] = {}
    work = deque([0])
    while work:
        i = work.popleft()
        symbols = set()
        for it in C[i]:
            if it.dot < len(it.prod.body):
                symbols.add(it.prod.body[it.dot])
        for X in sorted(symbols, key=lambda s: sym_order.get(s, 10**9)):
            J = goto_lr1(G, C[i], X, FIRST)
            if not J: continue
            found = None
            for idx, s in enumerate(C):
                if s == J:
                    found = idx; break
            if found is None:
                C.append(J); found = len(C) - 1; work.append(found)
            trans[(i, X)] = found
    return C, trans

def merge_lalr_from_lr1(
    C_lr1: List[Set[ItemLR1]],
    trans_lr1: Dict[Tuple[int, str], int]
) -> Tuple[List[Set[ItemLR1]], Dict[Tuple[int, str], int]]:
    core_to_states: Dict[frozenset, List[int]] = {}
    state_core: List[frozenset] = []
    for idx, I in enumerate(C_lr1):
        core = frozenset((it.prod, it.dot) for it in I)
        state_core.append(core)
        core_to_states.setdefault(core, []).append(idx)

    merged_states: List[Set[ItemLR1]] = []
    core_to_merged_index: Dict[frozenset, int] = {}

    for core, states in core_to_states.items():
        lookahead_map: Dict[Tuple[Production,int], Set[str]] = defaultdict(set)
        for s in states:
            for it in C_lr1[s]:
                lookahead_map[(it.prod, it.dot)].update(it.la)
        merged_items = {
            ItemLR1(prod=p, dot=d, la=tuple(sorted(la_set)))
            for (p, d), la_set in lookahead_map.items()
        }
        core_to_merged_index[core] = len(merged_states)
        merged_states.append(merged_items)

    merged_trans: Dict[Tuple[int, str], int] = {}
    for (i, X), j in trans_lr1.items():
        mi = core_to_merged_index[state_core[i]]
        mj = core_to_merged_index[state_core[j]]
        merged_trans[(mi, X)] = mj

    return merged_states, merged_trans

# =============================
# Parsing tables
# =============================
@dataclass
class Conflict:
    state: int
    symbol: str
    kind: str
    existing: str
    new: str

@dataclass
class ParseTable:
    ACTION: Dict[Tuple[int, str], str]
    GOTO: Dict[Tuple[int, str], int]
    conflicts: List[Conflict]

def prod_index(G: Grammar, p: Production) -> int:
    for idx, q in enumerate(G.prods):
        if q == p:
            return idx
    raise ValueError("Production not found")

def build_parsing_table_lr0(G: Grammar, C: List[Set[ItemLR0]], trans: Dict[Tuple[int, str], int]) -> ParseTable:
    ACTION: Dict[Tuple[int, str], str] = {}
    GOTO: Dict[Tuple[int, str], int] = {}
    conflicts: List[Conflict] = []
    for (i, X), j in trans.items():
        if X in G.terminals:
            key = (i, X); act = f"s{j}"
            if key in ACTION and ACTION[key] != act:
                conflicts.append(Conflict(i, X, 'shift/reduce', ACTION[key], act))
            ACTION[key] = act
        elif X in G.nonterminals:
            GOTO[(i, X)] = j
    for i, I in enumerate(C):
        for it in I:
            if it.dot == len(it.prod.body):
                if it.prod.head == G.start and it.prod.body == (G.prods[1].head,):
                    ACTION[(i, END)] = 'acc'
                else:
                    for a in G.terminals | {END}:
                        key = (i, a); new = f"r{prod_index(G, it.prod)}"
                        if key in ACTION and ACTION[key] != new:
                            kind = 'shift/reduce' if ACTION[key].startswith('s') else 'reduce/reduce'
                            conflicts.append(Conflict(i, a, kind, ACTION[key], new))
                        ACTION[key] = new
    return ParseTable(ACTION, GOTO, conflicts)

def build_parsing_table_slr(G: Grammar, C: List[Set[ItemLR0]], trans: Dict[Tuple[int, str], int], FOLLOW: Dict[str, Set[str]]) -> ParseTable:
    ACTION: Dict[Tuple[int, str], str] = {}
    GOTO: Dict[Tuple[int, str], int] = {}
    conflicts: List[Conflict] = []
    for (i, X), j in trans.items():
        if X in G.terminals:
            key = (i, X); act = f"s{j}"
            if key in ACTION and ACTION[key] != act:
                conflicts.append(Conflict(i, X, 'shift/reduce', ACTION[key], act))
            ACTION[key] = act
        elif X in G.nonterminals:
            GOTO[(i, X)] = j
    for i, I in enumerate(C):
        for it in I:
            if it.dot == len(it.prod.body):
                if it.prod.head == G.start and it.prod.body == (G.prods[1].head,):
                    ACTION[(i, END)] = 'acc'
                else:
                    for a in FOLLOW[it.prod.head] | {END}:
                        key = (i, a); new = f"r{prod_index(G, it.prod)}"
                        if key in ACTION and ACTION[key] != new:
                            kind = 'shift/reduce' if ACTION[key].startswith('s') else 'reduce/reduce'
                            conflicts.append(Conflict(i, a, kind, ACTION[key], new))
                        ACTION[key] = new
    return ParseTable(ACTION, GOTO, conflicts)

def build_parsing_table_clr(G: Grammar, C_lr1: List[Set[ItemLR1]], trans_lr1: Dict[Tuple[int, str], int]) -> ParseTable:
    ACTION: Dict[Tuple[int, str], str] = {}
    GOTO: Dict[Tuple[int, str], int] = {}
    conflicts: List[Conflict] = []
    for (i, X), j in trans_lr1.items():
        if X in G.terminals:
            key = (i, X); act = f"s{j}"
            if key in ACTION and ACTION[key] != act:
                kind = 'shift/reduce' if ACTION[key].startswith('r') else 'reduce/reduce'
                conflicts.append(Conflict(i, X, kind, ACTION[key], act))
            ACTION[key] = act
        elif X in G.nonterminals:
            GOTO[(i, X)] = j
    for i, I in enumerate(C_lr1):
        for it in I:
            if it.dot == len(it.prod.body):
                if it.prod.head == G.prods[0].head and it.prod.body == G.prods[0].body and END in it.la:
                    ACTION[(i, END)] = 'acc'
                else:
                    r = f"r{prod_index(G, it.prod)}"
                    for a in it.la:
                        key = (i, a)
                        if key in ACTION and ACTION[key] != r:
                            kind = 'shift/reduce' if ACTION[key].startswith('s') else 'reduce/reduce'
                            conflicts.append(Conflict(i, a, kind, ACTION[key], r))
                        ACTION[key] = r
    return ParseTable(ACTION, GOTO, conflicts)

def build_parsing_table_lalr(G: Grammar, C_lalr: List[Set[ItemLR1]], trans_lalr: Dict[Tuple[int, str], int]) -> ParseTable:
    ACTION: Dict[Tuple[int, str], str] = {}
    GOTO: Dict[Tuple[int, str], int] = {}
    conflicts: List[Conflict] = []
    for (i, X), j in trans_lalr.items():
        if X in G.terminals:
            key = (i, X); act = f"s{j}"
            if key in ACTION and ACTION[key] != act:
                kind = 'shift/reduce' if ACTION[key].startswith('r') else 'reduce/reduce'
                conflicts.append(Conflict(i, X, kind, ACTION[key], act))
            ACTION[key] = act
        elif X in G.nonterminals:
            GOTO[(i, X)] = j
    for i, I in enumerate(C_lalr):
        for it in I:
            if it.dot == len(it.prod.body):
                if it.prod.head == G.prods[0].head and it.prod.body == G.prods[0].body and END in it.la:
                    ACTION[(i, END)] = 'acc'
                else:
                    r = f"r{prod_index(G, it.prod)}"
                    for a in it.la:
                        key = (i, a)
                        if key in ACTION and ACTION[key] != r:
                            kind = 'shift/reduce' if ACTION[key].startswith('s') else 'reduce/reduce'
                            conflicts.append(Conflict(i, a, kind, ACTION[key], r))
                        ACTION[key] = r
    return ParseTable(ACTION, GOTO, conflicts)

# =============================
# Verdict + paragraph
# =============================
def grammar_verdict(G: Grammar, FIRST, FOLLOW,
                    C_lr0, trans_lr0,
                    C_lr1=None, trans_lr1=None) -> Tuple[str, Dict[str,int]]:
    conf: Dict[str, int] = {}
    t_lr0 = build_parsing_table_lr0(G, C_lr0, trans_lr0)
    conf["LR(0)"] = len(t_lr0.conflicts)
    t_slr = build_parsing_table_slr(G, C_lr0, trans_lr0, FOLLOW)
    conf["SLR(1)"] = len(t_slr.conflicts)
    if C_lr1 is None or trans_lr1 is None:
        sym_order = build_symbol_order(G)
        C_lr1, trans_lr1 = canonical_collection_lr1(G, FIRST, sym_order)
    C_lalr, trans_lalr = merge_lalr_from_lr1(C_lr1, trans_lr1)
    t_lalr = build_parsing_table_lalr(G, C_lalr, trans_lalr)
    conf["LALR(1)"] = len(t_lalr.conflicts)
    t_clr = build_parsing_table_clr(G, C_lr1, trans_lr1)
    conf["CLR(1)"] = len(t_clr.conflicts)
    for name in ["LR(0)", "SLR(1)", "LALR(1)", "CLR(1)"]:
        if conf[name] == 0:
            return name, conf
    best = min(conf, key=lambda k: conf[k])
    return f"Ambiguous / needs refactor (best: {best})", conf

def verdict_paragraph(verdict: str, confmap: Dict[str, int]) -> str:
    order = ["LR(0)", "SLR(1)", "LALR(1)", "CLR(1)"]
    lines = []
    if verdict in order:
        idx = order.index(verdict)
        req = " ⟶ ".join(order[:idx+1])
        lines.append(f"**Conclusion:** The grammar is **{verdict}** because its {verdict} table has **0 conflicts**.")
        if idx > 0:
            failed = [k for k in order[:idx] if confmap.get(k, 0) > 0]
            if failed:
                why = ", ".join(f"{k}: {confmap[k]} conflicts" for k in failed)
                lines.append(f"It **fails** lower methods ({', '.join(order[:idx])}) due to: {why}.")
        stronger = [k for k in order[idx+1:] if confmap.get(k, 0) == 0]
        if stronger:
            lines.append(f"Stronger methods ({', '.join(stronger)}) also show 0 conflicts.")
        lines.append(f"Read left→right: **{req}**.")
    else:
        lines.append(f"**Conclusion:** {verdict}. "
                     f"Conflict summary — " +
                     ", ".join(f"{k}:{confmap[k]}" for k in ["LR(0)","SLR(1)","LALR(1)","CLR(1)"]))
    return "\n\n".join(lines)

# =============================
# DOT + adjacency
# =============================
def dfa_dot(C_states: List[Set[Any]], trans: Dict[Tuple[int, str], int], item_key=None) -> str:
    lines = ["digraph DFA {", "rankdir=LR;", "node [shape=circle];"]
    for i in range(len(C_states)):
        items_sorted = sorted(C_states[i], key=item_key) if item_key else list(C_states[i])
        label_items = "\\l".join(str(it) for it in items_sorted) + "\\l"
        lines.append(f'  I{i} [label="I{i}:\\n{label_items}", shape=box]')
    for (i, X), j in trans.items():
        esc = X.replace('"', '\\"')
        lines.append(f'  I{i} -> I{j} [label="{esc}"]')
    lines.append("}")
    return "\n".join(lines)

def adjacency_list(trans: Dict[Tuple[int, str], int]) -> Dict[int, List[Tuple[str, int]]]:
    adj: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
    for (i, X), j in trans.items():
        adj[i].append((X, j))
    for v in adj.values():
        v.sort(key=lambda x: x[0])
    return dict(adj)

# =============================
# Tutor facts + intents (with memory)
# =============================
FACTS_SYSTEM_PROMPT = (
    "You are a strict, helpful tutor for LR-family parsers. "
    "Explain ONLY using the provided <Facts>. "
    "If a needed fact is missing, say what is missing. Use bullet points when helpful."
)
GENERAL_SYSTEM_PROMPT = "You are a helpful, concise assistant."

def detect_intent(q: str) -> Tuple[str, dict]:
    ql = (q or "").lower().strip()
    if ql.startswith("/tutor"): return "force_tutor", {}
    if ql.startswith("/ask"): return "force_general", {}
    if ql.startswith("/verdict") or ql == "verdict": return "verdict_only", {}
    if "conflict" in ql: return "conflicts", {}
    if any(k in ql for k in ["total number of items","items total","how many items","items count","number of items"]): return "items_total", {}
    if any(k in ql for k in ["how many states","total number of states","states count","number of states","summary","result"]): return "run_summary", {}
    m = re.search(r"action\[(\d+)\s*,\s*('?)([^'\]]+)\2\]", ql)
    if m: return "action_cell", {"i": int(m.group(1)), "a": m.group(3)}
    mg = re.search(r"goto\[(\d+)\s*,\s*([A-Za-z0-9_']+)\]", ql)
    if mg: return "goto_cell", {"i": int(mg.group(1)), "A": mg.group(2)}
    ms = re.search(r"\bi\s*(\d+)\b", ql)
    if "state" in ql or ms: return "state", {"k": int(ms.group(1)) if ms else None}
    parser_keywords = ["grammar","first","follow","lr(0)","slr","lalr","clr","item","items","goto","action","parsing table","dfa","closure"]
    if any(kw in ql for kw in parser_keywords): return "run_summary", {}
    return "general", {}

def item_sort_key_default(it: Any):
    return (it.prod.head, it.prod.body, it.dot, tuple(getattr(it, "la", ())))

def pack_facts_verdict(ctx) -> str:
    v = ctx.get("verdict")
    cm = ctx.get("confmap", {})
    if not v: return "No run available."
    parts = [f"Verdict: {v}"]
    if cm:
        parts.append("ConflictsByVariant: " + ", ".join(f"{k}:{cm.get(k,'NA')}" for k in ["LR(0)","SLR(1)","LALR(1)","CLR(1)"]))
    return "\n".join(parts)

def pack_facts_run_summary(ctx) -> str:
    G, Cshow, table, variant = ctx.get("G"), ctx.get("C_show"), ctx.get("table"), ctx.get("variant")
    if not G or not Cshow: return "No run available."
    conflicts = getattr(table, "conflicts", []) if table else []
    items_total = sum(len(I) for I in Cshow)
    key = ctx.get("item_key", item_sort_key_default)
    verdict = ctx.get("verdict")
    confmap = ctx.get("confmap", {})
    lines = [
        f"Variant: {variant}",
        f"States: {len(Cshow)}",
        f"ItemsTotal: {items_total}",
        f"Nonterminals: {len(G.nonterminals)}",
        f"Terminals: {len(G.terminals)}",
        f"Conflicts (current table): {len(conflicts)}" if table else "Conflicts (current table): N/A",
    ]
    if verdict:
        lines.append(f"Verdict: {verdict}")
    if confmap:
        lines.append("ConflictsByVariant: " + ", ".join(
            f"{k}:{confmap.get(k, 'NA')}" for k in ["LR(0)","SLR(1)","LALR(1)","CLR(1)"]
        ))
    lines.append("I0 items (sample):")
    lines += [f"  - {it}" for it in sorted(list(Cshow[0]), key=key)[:4]]
    if len(Cshow) > 1:
        lines.append(f"I{len(Cshow)-1} items (sample):")
        lines += [f"  - {it}" for it in sorted(list(Cshow[-1]), key=key)[:4]]
    return "\n".join(lines)

def pack_facts_items_total(ctx) -> str:
    Cshow = ctx.get("C_show")
    if not Cshow: return "No run available."
    counts = [len(I) for I in Cshow]
    total = sum(counts)
    lines = [
        f"States: {len(counts)}",
        f"ItemsTotal: {total}",
        "PerState (first 25): " + ", ".join(f"I{i}:{n}" for i, n in list(enumerate(counts))[:25]),
    ]
    if len(counts) > 25: lines.append(f"... (+{len(counts)-25} more states)")
    return "\n".join(lines)

def pack_facts_state(ctx, k: int) -> str:
    Cshow, trans_show, table = ctx.get("C_show"), ctx.get("trans_show"), ctx.get("table")
    if not Cshow: return "No run available."
    if k is None or k < 0 or k >= len(Cshow): return f"State I{k} is out of range (0..{len(Cshow)-1})."
    key = ctx.get("item_key", item_sort_key_default)
    I = Cshow[k]
    outs = [(sym, j) for (i, sym), j in trans_show.items() if i == k]
    lines = [f"State: I{k}", "Items:"]
    lines += [f"  - {it}" for it in sorted(I, key=key)]
    if outs:
        lines.append("Outgoing transitions:")
        lines += [f"  - on {sym} → I{j}" for sym, j in outs]
    if table:
        acts = [f"ACTION[{i},{a}]={v}" for (i,a),v in table.ACTION.items() if i==k]
        gts  = [f"GOTO[{i},{A}]={v}" for (i,A),v in table.GOTO.items() if i==k]
        if acts or gts:
            lines.append("Table entries:")
            lines += [f"  - {s}" for s in sorted(acts+gts)]
    return "\n".join(lines)

def pack_facts_action_cell(ctx, i: int, a: str) -> str:
    Cshow, table = ctx.get("C_show"), ctx.get("table")
    if not Cshow: return "No run available."
    if table is None: return "No ACTION table available at this output level."
    key = ctx.get("item_key", item_sort_key_default)
    val = table.ACTION.get((i, a))
    lines = [f"Cell: ACTION[{i}, {a}] = {val if val is not None else '∅'}"]
    if 0 <= i < len(Cshow):
        lines.append(f"State I{i} items:")
        lines += [f"  - {it}" for it in sorted(Cshow[i], key=key)]
    return "\n".join(lines)

def pack_facts_goto_cell(ctx, i: int, A: str) -> str:
    Cshow, table = ctx.get("C_show"), ctx.get("table")
    if not Cshow: return "No run available."
    if table is None: return "No GOTO table available at this output level."
    key = ctx.get("item_key", item_sort_key_default)
    val = table.GOTO.get((i, A))
    lines = [f"Cell: GOTO[{i}, {A}] = {val if val is not None else '∅'}"]
    if 0 <= i < len(Cshow):
        lines.append(f"State I{i} items:")
        lines += [f"  - {it}" for it in sorted(Cshow[i], key=key)]
    return "\n".join(lines)

def pack_facts_conflicts(ctx) -> str:
    Cshow, table = ctx.get("C_show"), ctx.get("table")
    if not Cshow: return "No run available."
    if table is None: return "No conflicts table at this level."
    if not table.conflicts: return "Conflicts: 0"
    key = ctx.get("item_key", item_sort_key_default)
    lines = [f"Conflicts: {len(table.conflicts)}"]
    for c in table.conflicts[:20]:
        lines.append(f"- State {c.state} on '{c.symbol}': {c.kind} ({c.existing} vs {c.new})")
        for it in sorted(Cshow[c.state], key=key):
            lines.append(f"    · {it}")
    return "\n".join(lines)

def explain_question_with_llm(question: str, ctx: dict, temperature: float = 0.2,
                              history: Optional[List[Dict[str,str]]] = None,
                              mode: str = "tutor") -> str:
    # intent
    intent, args = detect_intent(question)
    # pick facts or general
    if intent in ("force_general","general"):
        return openai_chat_with_history(GENERAL_SYSTEM_PROMPT, history or [], question.replace("/ask","",1).strip(), temperature, 512)
    if intent == "verdict_only":
        facts = pack_facts_verdict(ctx)
    elif intent == "items_total":
        facts = pack_facts_items_total(ctx)
    elif intent == "run_summary":
        facts = pack_facts_run_summary(ctx)
    elif intent == "state":
        facts = pack_facts_state(ctx, args.get("k"))
    elif intent == "action_cell":
        facts = pack_facts_action_cell(ctx, args["i"], args["a"])
    elif intent == "goto_cell":
        facts = pack_facts_goto_cell(ctx, args["i"], args["A"])
    elif intent == "conflicts":
        facts = pack_facts_conflicts(ctx)
    elif intent == "force_tutor":
        facts = pack_facts_run_summary(ctx)
    else:
        if not ctx.get("C_show"):
            return openai_chat_with_history(GENERAL_SYSTEM_PROMPT, history or [], question, temperature, 512)
        facts = pack_facts_run_summary(ctx)
    if facts.strip() == "No run available.":
        return openai_chat_with_history(GENERAL_SYSTEM_PROMPT, history or [], question, temperature, 512)
    user_msg = f"Question:\n{question}\n\n<Facts>\n{facts}\n</Facts>\n\nAnswer ONLY from the facts."
    return openai_chat_with_history(FACTS_SYSTEM_PROMPT, history or [], user_msg, temperature, 256)

# =============================
# Chat-run helpers
# =============================
def compute_ctx_from_grammar_text(grammar_text: str, variant: str, level: str, compact_mode: bool):
    G0 = Grammar.from_text(grammar_text)
    G = G0.augment()
    FIRST = compute_first_sets(G)
    FOLLOW = compute_follow_sets(G, FIRST)
    sym_order = build_symbol_order(G)
    item_key = item_sort_key_factory(G)

    C_lr0, trans_lr0 = canonical_collection_lr0(G, sym_order)

    if variant == "LR(0)":
        C_show, trans_show = C_lr0, trans_lr0
        table = build_parsing_table_lr0(G, C_lr0, trans_lr0) if level.endswith("Conflicts)") else None
        C_lr1_v, trans_lr1_v = None, None
    elif variant == "SLR(1)":
        C_show, trans_show = C_lr0, trans_lr0
        table = build_parsing_table_slr(G, C_lr0, trans_lr0, FOLLOW) if level.endswith("Conflicts)") else None
        C_lr1_v, trans_lr1_v = None, None
    elif variant == "CLR(1)":
        C_lr1, trans_lr1 = canonical_collection_lr1(G, FIRST, sym_order)
        C_show, trans_show = C_lr1, trans_lr1
        table = build_parsing_table_clr(G, C_lr1, trans_lr1) if level.endswith("Conflicts)") else None
        C_lr1_v, trans_lr1_v = C_lr1, trans_lr1
    else:
        C_lr1, trans_lr1 = canonical_collection_lr1(G, FIRST, sym_order)
        C_lalr, trans_lalr = merge_lalr_from_lr1(C_lr1, trans_lr1)
        C_show, trans_show = C_lalr, trans_lalr
        table = build_parsing_table_lalr(G, C_lalr, trans_lalr) if level.endswith("Conflicts)") else None
        C_lr1_v, trans_lr1_v = C_lr1, trans_lr1

    verdict, confmap = grammar_verdict(G, FIRST, FOLLOW, C_lr0, trans_lr0, C_lr1_v, trans_lr1_v)

    state_item_counts = [len(I) for I in C_show]
    items_total = sum(state_item_counts)
    ctx = {
        "G": G,
        "FIRST": FIRST,
        "FOLLOW": FOLLOW,
        "C_show": C_show if not compact_mode else C_show[:min(len(C_show), 12)],
        "trans_show": trans_show,
        "table": table,
        "variant": variant,
        "item_key": item_key,
        "verdict": verdict,
        "confmap": confmap,
    }
    conflicts = getattr(table, "conflicts", []) if table else []
    quick = (
        f"✅ Run complete\n"
        f"- Variant: {variant}\n"
        f"- States: {len(C_show)}\n"
        f"- Items total: {items_total}\n"
        f"- Nonterminals: {len(G.nonterminals)}, Terminals: {len(G.terminals)}\n"
        f"- Conflicts: {len(conflicts) if table else 'N/A at this level'}\n"
        f"- Verdict: {verdict}"
    )
    return ctx, quick

def extract_grammar_from_message(msg: str) -> Optional[str]:
    text = msg.strip()
    if text.lower().startswith("/run"):
        grammar_text = text[4:].strip()
        return grammar_text if grammar_text else None
    m = re.search(r"```(.*?)```", text, flags=re.DOTALL)
    if m:
        block = m.group(1).strip()
        lines = block.splitlines()
        if len(lines) >= 2 and len(lines[0]) <= 12 and \
           not lines[0].startswith("NT:") and not lines[0].startswith("T:") and not lines[0].startswith("S:"):
            block = "\n".join(lines[1:]).strip()
        has_nt = any(l.strip().startswith("NT:") for l in block.splitlines())
        has_t  = any(l.strip().startswith("T:")  for l in block.splitlines())
        has_s  = any(l.strip().startswith("S:")  for l in block.splitlines())
        if has_nt and has_t and has_s:
            return block
    return None

# =============================
# Streamlit UI
# =============================
st.set_page_config(page_title="LR Parser Simulator", layout="wide")
st.title("📘 LR-family Parser Simulator (LR(0) / SLR(1) / LALR(1) / CLR(1))")

with st.sidebar:
    st.header("Configuration")
    variant = st.radio("Parser variant", ["LR(0)", "SLR(1)", "LALR(1)", "CLR(1)"], index=0, key="variant_radio")
    level = st.radio("Output level", ["Level A (Items)", "Level B (Items + DFA)", "Level C (Tables + Conflicts)"], index=2, key="level_radio")
    st.markdown("---")
    st.header("🤖 Chat")
    st.caption(f"Model: `{LLM_MODEL}` via OpenAI API")
    enable_chat = st.toggle("Enable chat", value=True, key="enable_chat_toggle")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.2, 0.05, key="temp_slider")
    compact_mode = st.toggle("Compact tutor facts", value=True, key="compact_toggle")
    st.caption("Paste grammar in ```…``` or use /run. Force modes: /tutor, /ask, /verdict.")

# session state for chat memory
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []  # [{"role": "user"/"assistant", "content": "..."}]
if "run_ctx" not in st.session_state:
    st.session_state.run_ctx = {}

st.subheader("Grammar input")
example = """
# Example: Expr grammar
NT: E T F
T: id + * ( )
S: E
E -> E + T | T
T -> T * F | F
F -> ( E ) | id
""".strip()
grammar_text = st.text_area("Enter grammar (see format below)", value=example, height=220)
with st.expander("Format help"):
    st.markdown(
        """
        **Format:**
        - `NT:` space-separated nonterminals
        - `T:`  space-separated terminals
        - `S:`  start symbol
        - Productions: `A -> α | β` (use `ε` for epsilon)
        """
    )

col1, col2, col3 = st.columns([1,1,1])
with col1:
    run = st.button("Run simulation", type="primary", key="run_button")
with col2:
    download_aug = st.empty()
with col3:
    download_table = st.empty()

if run:
    try:
        G0 = Grammar.from_text(grammar_text)
        G = G0.augment()
        st.success(f"Grammar loaded. Start symbol: {G0.start} → augmented: {G.start}")

        sym_order = build_symbol_order(G)
        item_key = item_sort_key_factory(G)

        st.markdown("### Augmented Grammar")
        st.code("\n".join(str(p) for p in G.prods))
        download_aug.download_button("⬇️ Download augmented grammar",
                                     data="\n".join(str(p) for p in G.prods),
                                     file_name="augmented_grammar.txt",
                                     key="dl_aug")

        FIRST = compute_first_sets(G)
        FOLLOW = compute_follow_sets(G, FIRST)
        st.markdown("### FIRST & FOLLOW")
        cA, cB = st.columns(2)
        with cA: st.json({k: sorted(list(v)) for k, v in FIRST.items() if k in G.nonterminals})
        with cB: st.json({k: sorted(list(v)) for k, v in FOLLOW.items()})

        C_lr0, trans_lr0 = canonical_collection_lr0(G, sym_order)

        table = None
        C_lr1_local, trans_lr1_local = None, None
        if level == "Level C (Tables + Conflicts)":
            if variant == "LR(0)":
                C_show, trans_show = C_lr0, trans_lr0
                table = build_parsing_table_lr0(G, C_lr0, trans_lr0)
            elif variant == "SLR(1)":
                C_show, trans_show = C_lr0, trans_lr0
                table = build_parsing_table_slr(G, C_lr0, trans_lr0, FOLLOW)
            elif variant == "CLR(1)":
                C_lr1_local, trans_lr1_local = canonical_collection_lr1(G, FIRST, sym_order)
                C_show, trans_show = C_lr1_local, trans_lr1_local
                table = build_parsing_table_clr(G, C_lr1_local, trans_lr1_local)
            else:
                C_lr1_local, trans_lr1_local = canonical_collection_lr1(G, FIRST, sym_order)
                C_lalr, trans_lalr = merge_lalr_from_lr1(C_lr1_local, trans_lr1_local)
                C_show, trans_show = C_lalr, trans_lalr
                table = build_parsing_table_lalr(G, C_lalr, trans_lalr)
        else:
            if variant == "LR(0)":
                C_show, trans_show = C_lr0, trans_lr0
            elif variant == "SLR(1)":
                C_show, trans_show = C_lr0, trans_lr0
            elif variant == "CLR(1)":
                C_lr1_local, trans_lr1_local = canonical_collection_lr1(G, FIRST, sym_order)
                C_show, trans_show = C_lr1_local, trans_lr1_local
            else:
                C_lr1_local, trans_lr1_local = canonical_collection_lr1(G, FIRST, sym_order)
                C_lalr, trans_lalr = merge_lalr_from_lr1(C_lr1_local, trans_lr1_local)
                C_show, trans_show = C_lalr, trans_lalr

        st.metric("Total states", len(C_show))
        st.metric("Total items", sum(len(I) for I in C_show))

        st.markdown("### Canonical Collection (Items)")
        disp = C_show if not compact_mode else C_show[:min(len(C_show), 10)]
        for idx, I in enumerate(disp):
            with st.expander(f"I{idx} ({len(I)} items)"):
                # per-state radio (works)
                choice = st.radio(
                    f"What do you want for I{idx}?",
                    options=["Show items", "Explain this state", "Show transitions"],
                    index=0,
                    key=f"state_choice_{idx}",
                    horizontal=True
                )
                if choice == "Show items":
                    st.code("\n".join(str(it) for it in sorted(I, key=item_key)))
                elif choice == "Explain this state":
                    q = f"/tutor Explain state I{idx} for {variant}."
                    ans = explain_question_with_llm(
                        q, st.session_state.get("run_ctx", {}), temperature,
                        history=st.session_state.chat_messages, mode="tutor"
                    )
                    # show + append to memory
                    with st.chat_message("user"): st.markdown(q)
                    st.session_state.chat_messages.append({"role":"user","content":q})
                    with st.chat_message("assistant"): st.markdown(ans)
                    st.session_state.chat_messages.append({"role":"assistant","content":ans})
                else:  # Show transitions
                    outs = [(sym, j) for (i_, sym), j in trans_show.items() if i_ == idx]
                    if outs:
                        st.write({sym: f"I{j}" for sym, j in outs})
                    else:
                        st.info("No outgoing transitions from this state.")

        if level in ("Level B (Items + DFA)", "Level C (Tables + Conflicts)"):
            st.markdown("### DFA / State Transition Diagram")
            st.graphviz_chart(dfa_dot(C_show, trans_show, item_key), use_container_width=True)
            st.markdown("**Adjacency list**")
            st.json({f"I{k}": v for k, v in adjacency_list(trans_show).items()})

        if level == "Level C (Tables + Conflicts)" and table is not None:
            st.markdown("### Parsing Table")
            st.markdown("**ACTION**")
            action_rows = []
            terms = sorted(list(G.terminals | {END}))
            for i in range(len(C_show)):
                row = {"state": i}
                for a in terms:
                    row[a] = table.ACTION.get((i, a), "")
                action_rows.append(row)
            st.dataframe(action_rows, use_container_width=True)

            st.markdown("**GOTO**")
            goto_rows = []
            nonterms = sorted(list(G.nonterminals - {G.start}))
            for i in range(len(C_show)):
                row = {"state": i}
                for A in nonterms:
                    row[A] = table.GOTO.get((i, A), "")
                goto_rows.append(row)
            st.dataframe(goto_rows, use_container_width=True)

            if table.conflicts:
                st.warning(f"Conflicts detected: {len(table.conflicts)}")
                st.json([c.__dict__ for c in table.conflicts])
            else:
                st.success("No conflicts detected.")

            ci, ca = st.columns([1,1])
            with ci:
                i_val = st.number_input("state i", min_value=0, max_value=max(0, len(C_show)-1), step=1, value=0, key="cell_i")
            with ca:
                a_val = st.text_input("symbol (terminal/nonterminal)", value="$", key="cell_a")
            if st.button("🧠 Explain ACTION[i, a]", key="btn_action_explain"):
                q = f"/tutor What is ACTION[{int(i_val)}, {a_val}] and why?"
                ans = explain_question_with_llm(q, st.session_state.get("run_ctx", {}), temperature,
                                                history=st.session_state.chat_messages)
                with st.chat_message("user"): st.markdown(q)
                st.session_state.chat_messages.append({"role":"user","content":q})
                with st.chat_message("assistant"): st.markdown(ans)
                st.session_state.chat_messages.append({"role":"assistant","content":ans})
            if st.button("🧠 Explain GOTO[i, A]", key="btn_goto_explain"):
                q = f"/tutor What is GOTO[{int(i_val)}, {a_val}] and why?"
                ans = explain_question_with_llm(q, st.session_state.get("run_ctx", {}), temperature,
                                                history=st.session_state.chat_messages)
                with st.chat_message("user"): st.markdown(q)
                st.session_state.chat_messages.append({"role":"user","content":q})
                with st.chat_message("assistant"): st.markdown(ans)
                st.session_state.chat_messages.append({"role":"assistant","content":ans})

            def csv_bytes(rows: List[Dict[str, str]]) -> bytes:
                if not rows: return b""
                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                for r in rows: writer.writerow(r)
                return buf.getvalue().encode()
            st.download_button("⬇️ ACTION.csv", data=csv_bytes(action_rows), file_name="ACTION.csv", mime="text/csv", key="dl_action")
            st.download_button("⬇️ GOTO.csv", data=csv_bytes(goto_rows), file_name="GOTO.csv", mime="text/csv", key="dl_goto")

        # --- Conclusion (Verdict) ---
        verdict, confmap = grammar_verdict(
            G, FIRST, FOLLOW,
            C_lr0, trans_lr0,
            C_lr1_local, trans_lr1_local
        )
        st.markdown("### Conclusion (Grammar Class)")
        cols = st.columns(5)
        cols[0].metric("Verdict", verdict)
        cols[1].metric("LR(0) conflicts", confmap["LR(0)"])
        cols[2].metric("SLR(1) conflicts", confmap["SLR(1)"])
        cols[3].metric("LALR(1) conflicts", confmap["LALR(1)"])
        cols[4].metric("CLR(1) conflicts", confmap["CLR(1)"])
        st.markdown(verdict_paragraph(verdict, confmap))

        # Save tutor context (and item order key) for memory-based chat
        st.session_state.run_ctx = {
            "G": G,
            "FIRST": FIRST,
            "FOLLOW": FOLLOW,
            "C_show": C_show if not compact_mode else C_show[:min(len(C_show), 12)],
            "trans_show": trans_show,
            "table": table,
            "variant": variant,
            "item_key": item_sort_key_factory(G),
            "verdict": verdict,
            "confmap": confmap,
        }

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

st.markdown("---")
st.caption("Radios fixed • Chat remembers context • Per-state explain radios. CLR/LALR use LR(1) + core merge. Verdict is passed to tutor facts.")

# =============================
# Chat (memory) + chat-run
# =============================
if st.session_state.get("enable_chat_toggle", True):
    st.markdown("## 💬 Chat")
    # show existing history
    for m in st.session_state.chat_messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input("Ask anything… (paste grammar in ``` or use /run; /tutor, /ask, /verdict)")
    if prompt:
        with st.chat_message("user"): st.markdown(prompt)
        st.session_state.chat_messages.append({"role":"user","content":prompt})

        gtxt = extract_grammar_from_message(prompt)
        if gtxt:
            try:
                ctx, quick = compute_ctx_from_grammar_text(
                    grammar_text=gtxt,
                    variant=st.session_state.get("variant_radio", "LR(0)"),
                    level=st.session_state.get("level_radio", "Level C (Tables + Conflicts)"),
                    compact_mode=st.session_state.get("compact_toggle", True),
                )
                st.session_state.run_ctx = ctx
                reply = quick + "\n\nNow ask:\n- /verdict\n- total number of states\n- items total\n- explain I3\n- why is ACTION[2,'+']?\n- conflicts summary"
            except Exception as e:
                reply = f"❌ Could not run that grammar: {e}"
            with st.chat_message("assistant"): st.markdown(reply)
            st.session_state.chat_messages.append({"role":"assistant","content":reply})
        else:
            ans = explain_question_with_llm(
                prompt,
                st.session_state.get("run_ctx", {}),
                st.session_state.get("temp_slider", 0.2),
                history=st.session_state.chat_messages
            )
            with st.chat_message("assistant"): st.markdown(ans)
            st.session_state.chat_messages.append({"role":"assistant","content":ans})
else:
    st.info("Chat is disabled. Enable it from the sidebar.")
