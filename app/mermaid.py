"""ER model -> Mermaid erDiagram text.

The UI draws this next to the photo so you can check that the diagram was read
correctly before trusting the SQL.
"""
from __future__ import annotations

import re

from .compiler import infer_type, normalise_type, snake
from .schema import ERModel, Participant


def _type_word(sql_type: str) -> str:
    return re.sub(r"\(.*", "", sql_type).strip().lower().replace(" ", "_")


def _left(owner: Participant, other: Participant) -> str:
    one, must = owner.cardinality == "one", other.participation == "total"
    return {(True, True): "||", (True, False): "|o", (False, True): "}|", (False, False): "}o"}[(one, must)]


def _right(owner: Participant, other: Participant) -> str:
    one, must = owner.cardinality == "one", other.participation == "total"
    return {(True, True): "||", (True, False): "o|", (False, True): "|{", (False, False): "o{"}[(one, must)]


def _label(text: str) -> str:
    return '"' + re.sub(r'["\n]', " ", text or "") .strip() + '"' if (text or "").strip() else '"related to"'


def _attr_lines(attrs, weak: bool = False) -> list[str]:
    lines = []
    for a in attrs:
        key = " PK" if (a.primary_key or a.partial_key) else (" UK" if a.unique else "")
        note = "multivalued" if a.multivalued else "derived" if a.derived else "partial key" if a.partial_key and weak else ""
        names = [snake(c) for c in a.components] or [snake(a.name)]
        for n in names:
            typ = _type_word((normalise_type(a.type) if not a.components else None) or infer_type(n))
            lines.append(f"        {typ} {n}{key}" + (f' "{note}"' if note else ""))
    return lines


def to_mermaid(model: ERModel) -> str:
    out = ["erDiagram"]
    known = set()
    for e in model.entities:
        name = snake(e.name).upper()
        if name in known:
            continue
        known.add(name)
        body = _attr_lines(e.attributes, e.weak)
        out += [f"    {name} {{", *body, "    }"] if body else [f"    {name}"]
    for r in model.relationships:
        parts = [p for p in r.participants if snake(p.entity).upper() in known]
        if len(parts) != len(r.participants) or len(parts) < 2:
            continue
        if len(parts) == 2:
            a, b = parts
            line = "--" if r.identifying else ".."
            out.append(f"    {snake(a.entity).upper()} {_left(a, b)}{line}{_right(b, a)} {snake(b.entity).upper()} : {_label(r.name)}")
        else:
            hub = snake(r.name).upper()
            while hub in known:
                hub += "_REL"
            known.add(hub)
            body = _attr_lines(r.attributes)
            out += [f"    {hub} {{", *body, "    }"] if body else [f"    {hub}"]
            for p in parts:
                right = "o|" if p.cardinality == "one" else "o{"
                out.append(f"    {snake(p.entity).upper()} ||--{right} {hub} : {_label(p.role or r.name)}")
    return "\n".join(out) + "\n"
