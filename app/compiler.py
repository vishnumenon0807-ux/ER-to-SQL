"""ER model -> PostgreSQL DDL.

This part is deterministic. The vision model only reads the picture; every
decision about tables, keys and constraints is made here by the standard
ER-to-relational mapping rules, so the same model always gives the same SQL.

Mapping rules used:
  1. Strong entity            -> table, underlined attributes form the primary key
  2. Weak entity              -> table, PK = owner's PK + partial key, FK ON DELETE CASCADE
  3. 1:N relationship         -> FK on the N side (NOT NULL when participation is total)
  4. 1:1 relationship         -> FK + UNIQUE on the side with total participation
  5. M:N relationship         -> junction table, PK = both FKs, plus relationship attributes
  6. N-ary relationship       -> junction table referencing every participant
  7. Multivalued attribute    -> separate table (owner PK + value)
  8. Composite attribute      -> flattened into its component columns
  9. Derived attribute        -> not stored, noted in a comment
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .schema import Attribute, Entity, ERModel, Participant, Relationship

RESERVED = set("""
all analyse analyze and any array as asc asymmetric authorization between binary both case
cast check collate column constraint create cross current_date current_role current_time
current_timestamp current_user default deferrable desc distinct do else end except false
fetch for foreign freeze from full grant group having ilike in initially inner intersect
into is isnull join lateral leading left like limit localtime localtimestamp natural not
notnull null offset on only or order outer overlaps placing primary references returning
right select session_user similar some symmetric table tablesample then to trailing true
union unique user using variadic verbose when where window with
""".split())

TYPE_ALIASES = {
    "string": "TEXT", "str": "TEXT", "text": "TEXT", "varchar": "VARCHAR", "varchar2": "VARCHAR",
    "nvarchar": "VARCHAR", "char": "CHAR", "character": "CHAR", "int": "INTEGER", "integer": "INTEGER",
    "long": "BIGINT", "bigint": "BIGINT", "smallint": "SMALLINT", "serial": "INTEGER",
    "bigserial": "BIGINT", "number": "NUMERIC", "numeric": "NUMERIC", "decimal": "NUMERIC",
    "money": "NUMERIC(12,2)", "float": "DOUBLE PRECISION", "double": "DOUBLE PRECISION",
    "double precision": "DOUBLE PRECISION", "real": "REAL", "bool": "BOOLEAN", "boolean": "BOOLEAN",
    "date": "DATE", "time": "TIME", "datetime": "TIMESTAMP", "timestamp": "TIMESTAMP",
    "timestamptz": "TIMESTAMPTZ", "uuid": "UUID", "json": "JSONB", "jsonb": "JSONB",
}


def snake(name: str) -> str:
    """'Dept No.' -> dept_no, 'StudentID' -> student_id, 'empName' -> emp_name."""
    s = re.sub(r"[^0-9A-Za-z]+", "_", (name or "").strip())
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s[:55] or "unnamed"


def quote(name: str) -> str:
    return f'"{name}"' if name in RESERVED or name[0].isdigit() else name


def normalise_type(raw: Optional[str]) -> Optional[str]:
    """Accept a type written on the diagram only if it maps to a known PostgreSQL type."""
    if not raw:
        return None
    m = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9 ]*?)\s*(\(\s*\d+\s*(,\s*\d+\s*)?\))?\s*", raw)
    if not m:
        return None
    base = TYPE_ALIASES.get(re.sub(r"\s+", " ", m.group(1).lower()))
    if base is None:
        return None
    args = re.sub(r"\s+", "", m.group(2) or "")
    return base + args if args and base in {"VARCHAR", "CHAR", "NUMERIC"} else base


def infer_type(column: str) -> str:
    """Guess a type from the column name when the diagram does not give one."""
    t = set(column.split("_"))
    if t & {"phone", "mobile", "email", "address", "name", "title", "description", "desc", "url",
            "code", "zip", "pincode", "pin", "city", "state", "country", "street", "gender",
            "status", "type", "password", "isbn", "ssn", "location", "grade", "designation"}:
        return "TEXT"
    if column.startswith(("is_", "has_")):
        return "BOOLEAN"
    if column.endswith("_at") or t & {"timestamp", "datetime"}:
        return "TIMESTAMPTZ"
    if t & {"date", "dob", "birthdate", "birthday", "doj"} or column.endswith("_on"):
        return "DATE"
    if t & {"time"}:
        return "TIME"
    if t & {"price", "amount", "salary", "cost", "fee", "fees", "balance", "total", "gpa", "cgpa",
            "rating", "percent", "percentage", "marks", "budget", "wage", "rate", "discount"}:
        return "NUMERIC(12,2)"
    if t & {"age", "year", "qty", "quantity", "count", "credits", "credit", "semester", "sem",
            "capacity", "duration", "stock", "floor", "hours", "id", "no", "num", "number"}:
        return "INTEGER"
    return "TEXT"


def _abbreviates(short: str, full: str) -> bool:
    """True if 'dept' could be short for 'department' (same first letter, letters in order)."""
    if not short or short[0] != full[0]:
        return False
    it = iter(full)
    return all(ch in it for ch in short)


@dataclass
class Column:
    name: str
    type: str
    not_null: bool = False
    unique: bool = False


@dataclass
class ForeignKey:
    columns: list[str]
    ref_table: str
    ref_columns: list[str]
    on_delete: Optional[str] = None


@dataclass
class Table:
    name: str
    origin: str
    columns: list[Column] = field(default_factory=list)
    pk: list[str] = field(default_factory=list)
    uniques: list[list[str]] = field(default_factory=list)
    fks: list[ForeignKey] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)

    def has(self, name: str) -> bool:
        return any(c.name == name for c in self.columns)

    def col(self, name: str) -> Column:
        return next(c for c in self.columns if c.name == name)


@dataclass
class CompileResult:
    sql: str
    warnings: list[str]
    tables: list[Table]


class Compiler:
    def __init__(self, model: ERModel, drop_existing: bool = False, fk_indexes: bool = True):
        self.model = model
        self.drop_existing = drop_existing
        self.fk_indexes = fk_indexes
        self.warnings: list[str] = []
        self.tables: list[Table] = []
        self.by_entity: dict[str, Table] = {}
        self.entities: dict[str, Entity] = {}
        self.multivalued: list[tuple[Table, Attribute]] = []
        self.consumed: set[int] = set()

    # ---------- helpers ----------

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def free_name(self, taken: set[str], name: str) -> str:
        if name not in taken:
            return name
        i = 2
        while f"{name}_{i}" in taken:
            i += 1
        return f"{name}_{i}"

    def table_name(self, wanted: str) -> str:
        return self.free_name({t.name for t in self.tables}, wanted)

    def columns_for(self, a: Attribute, where: str) -> list[tuple[str, str]]:
        if a.components:
            return [(snake(c), infer_type(snake(c))) for c in a.components]
        name = snake(a.name)
        typ = normalise_type(a.type)
        if a.type and typ is None:
            self.warn(f"{where}: type '{a.type}' on '{a.name}' is not a PostgreSQL type I recognise, guessed from the name instead.")
        return [(name, typ or infer_type(name))]

    def add_plain_attributes(self, t: Table, attrs: list[Attribute], where: str, keys: bool) -> list[str]:
        """Add ordinary attributes as columns. Returns the names of key columns."""
        key_cols: list[str] = []
        for a in attrs:
            if a.derived:
                t.comments.append(f"derived attribute '{a.name}' is not stored; compute it in a query or view")
                continue
            if a.multivalued:
                if keys:
                    self.multivalued.append((t, a))
                else:
                    self.warn(f"{where}: multivalued attribute '{a.name}' on a relationship was skipped.")
                continue
            is_key = a.primary_key or a.partial_key
            for cname, ctype in self.columns_for(a, where):
                cname = self.free_name({c.name for c in t.columns}, cname)
                t.columns.append(Column(cname, ctype, not_null=not a.nullable and not is_key,
                                        unique=a.unique and not is_key))
                if is_key:
                    key_cols.append(cname)
        return key_cols

    def add_fk(self, t: Table, ref: Table, *, role: Optional[str], rel: str, not_null: bool,
               on_delete: Optional[str], unique: bool = False, front: bool = False) -> list[str]:
        taken = {c.name for c in t.columns}
        new: list[Column] = []
        for rc in ref.pk:
            stem = rc[len(ref.name) + 1:] if rc.startswith(ref.name + "_") else rc
            if role:
                cand = f"{snake(role)}_{stem}"
            elif rc == "id":
                cand = f"{ref.name}_id"
            elif ref.name in rc or _abbreviates(rc.split("_")[0], ref.name):
                cand = rc
            else:
                cand = f"{ref.name}_{rc}"
            if cand in taken:
                cand = self.free_name(taken, f"{snake(rel)}_{stem}")
            taken.add(cand)
            base_type = ref.col(rc).type.split(" GENERATED")[0]
            new.append(Column(cand, base_type, not_null=not_null))
        t.columns[0:0] = new if front else []
        if not front:
            t.columns.extend(new)
        names = [c.name for c in new]
        t.fks.append(ForeignKey(list(names), ref.name, list(ref.pk), on_delete))
        if unique:
            t.uniques.append(names)
        return names

    def ensure_pk(self, t: Table) -> None:
        if t.pk:
            return
        name = self.free_name({c.name for c in t.columns}, f"{t.name}_id")
        t.columns.insert(0, Column(name, "BIGINT GENERATED ALWAYS AS IDENTITY"))
        t.pk = [name]
        self.warn(f"Entity '{t.origin}' has no underlined key attribute, so I added a surrogate key '{name}'.")

    def lookup(self, entity_name: str) -> Optional[Table]:
        return self.by_entity.get(snake(entity_name))

    # ---------- pipeline ----------

    def compile(self) -> CompileResult:
        if not self.model.entities:
            self.warn("No entities were found in the diagram.")
        self.build_entity_tables()
        self.resolve_weak_entities()
        for t in list(self.tables):
            self.ensure_pk(t)
        self.build_relationships()
        self.build_multivalued()
        ordered, deferred = self.order_tables()
        return CompileResult(self.render(ordered, deferred), self.warnings, ordered)

    def build_entity_tables(self) -> None:
        for e in self.model.entities:
            key = snake(e.name)
            if key in self.by_entity:
                self.warn(f"Entity '{e.name}' appears twice; the second copy was ignored.")
                continue
            t = Table(name=key, origin=e.name)
            t.pk = self.add_plain_attributes(t, e.attributes, f"Entity '{e.name}'", keys=True)
            if not e.attributes:
                self.warn(f"Entity '{e.name}' has no attributes.")
            self.tables.append(t)
            self.by_entity[key] = t
            self.entities[key] = e

    def find_owner(self, e: Entity) -> Optional[tuple[int, Relationship, list[Participant]]]:
        me = snake(e.name)
        candidates = []
        for i, r in enumerate(self.model.relationships):
            names = [snake(p.entity) for p in r.participants]
            others = [p for p in r.participants if snake(p.entity) != me]
            if me in names and others and all(self.lookup(p.entity) for p in others):
                candidates.append((i, r, others))
        for c in candidates:
            if c[1].identifying:
                return c
        for c in candidates:
            mine = next(p for p in c[1].participants if snake(p.entity) == me)
            if len(c[1].participants) == 2 and mine.cardinality == "many" and c[2][0].cardinality == "one":
                self.warn(f"Weak entity '{e.name}' has no identifying relationship marked; assumed '{c[1].name}' with owner '{c[2][0].entity}'.")
                return c
        return None

    def resolve_weak_entities(self) -> None:
        pending = [e for e in self.entities.values() if e.weak]
        resolved: set[str] = set()
        while pending:
            progressed = False
            for e in list(pending):
                key = snake(e.name)
                t = self.by_entity[key]
                found = self.find_owner(e)
                if found is None:
                    self.warn(f"Weak entity '{e.name}' has no owner I could find, so it was treated as a strong entity.")
                    pending.remove(e); resolved.add(key); progressed = True
                    continue
                idx, rel, owners = found
                waiting = [p for p in owners if self.entities[snake(p.entity)].weak and snake(p.entity) not in resolved]
                if waiting:
                    continue
                for p in owners:
                    self.ensure_pk(self.lookup(p.entity))
                partial = list(t.pk)
                if not partial:
                    self.warn(f"Weak entity '{e.name}' has no partial key (dashed underline); its key is only the owner's key.")
                owner_cols: list[str] = []
                for p in reversed(owners):
                    owner_cols = self.add_fk(t, self.lookup(p.entity), role=p.role, rel=rel.name,
                                             not_null=False, on_delete="CASCADE", front=True) + owner_cols
                t.pk = owner_cols + partial
                extra = self.add_plain_attributes(t, rel.attributes, f"Relationship '{rel.name}'", keys=False)
                t.pk += extra
                self.consumed.add(idx)
                pending.remove(e); resolved.add(key); progressed = True
            if not progressed:
                for e in pending:
                    self.warn(f"Weak entity '{e.name}' is part of a circular ownership chain and was treated as a strong entity.")
                break

    def build_relationships(self) -> None:
        for i, r in enumerate(self.model.relationships):
            if i in self.consumed:
                continue
            where = f"Relationship '{r.name}'"
            missing = [p.entity for p in r.participants if self.lookup(p.entity) is None]
            if missing:
                self.warn(f"{where} refers to unknown entity {', '.join(repr(m) for m in missing)} and was skipped.")
                continue
            if len(r.participants) < 2:
                self.warn(f"{where} connects fewer than two entities and was skipped.")
                continue
            if len(r.participants) == 2:
                a, b = r.participants
                if a.cardinality == "many" and b.cardinality == "many":
                    self.junction(r)
                elif a.cardinality == "one" and b.cardinality == "one":
                    holder, other = (a, b) if (a.participation == "total" and b.participation != "total") else (b, a)
                    self.reference(r, holder, other, unique=True)
                else:
                    many, one = (a, b) if a.cardinality == "many" else (b, a)
                    self.reference(r, many, one, unique=False)
            else:
                self.junction(r)

    def reference(self, r: Relationship, holder: Participant, target: Participant, unique: bool) -> None:
        t, ref = self.lookup(holder.entity), self.lookup(target.entity)
        not_null = holder.participation == "total"
        if t is ref and not_null:
            not_null = False
            self.warn(f"Relationship '{r.name}' is recursive, so its foreign key is nullable (the first row has nothing to point at).")
        self.add_fk(t, ref, role=target.role, rel=r.name, not_null=not_null,
                    on_delete=None if not_null else "SET NULL", unique=unique)
        self.add_plain_attributes(t, r.attributes, f"Relationship '{r.name}'", keys=False)

    def junction(self, r: Relationship) -> None:
        refs = [self.lookup(p.entity) for p in r.participants]
        wanted = snake(r.name)
        if wanted == "unnamed" or wanted in {t.name for t in self.tables}:
            wanted = "_".join(dict.fromkeys(t.name for t in refs))
        t = Table(name=self.table_name(wanted), origin=r.name)
        pk: list[str] = []
        many = [p for p in r.participants if p.cardinality == "many"]
        for p, ref in zip(r.participants, refs):
            cols = self.add_fk(t, ref, role=p.role, rel=r.name, not_null=True, on_delete="CASCADE")
            if len(r.participants) == 2 or not many or p.cardinality == "many":
                pk += cols
        pk += self.add_plain_attributes(t, r.attributes, f"Relationship '{r.name}'", keys=False)
        t.pk = pk
        for c in t.columns:
            if c.name in pk:
                c.not_null = False
        self.tables.append(t)

    def build_multivalued(self) -> None:
        for owner, a in self.multivalued:
            t = Table(name=self.table_name(f"{owner.name}_{snake(a.name)}"), origin=f"{owner.origin}.{a.name}")
            cols = self.add_fk(t, owner, role=None, rel=a.name, not_null=False, on_delete="CASCADE")
            for cname, ctype in self.columns_for(a, f"Entity '{owner.origin}'"):
                cname = self.free_name({c.name for c in t.columns}, cname)
                t.columns.append(Column(cname, ctype))
                cols.append(cname)
            t.pk = cols
            t.comments.append(f"multivalued attribute '{a.name}' of {owner.origin}")
            self.tables.append(t)

    def order_tables(self) -> tuple[list[Table], list[tuple[Table, ForeignKey]]]:
        """Parents before children. FKs that close a cycle are added afterwards with ALTER TABLE."""
        remaining = list(self.tables)
        done: set[str] = set()
        ordered: list[Table] = []
        deferred: list[tuple[Table, ForeignKey]] = []
        while remaining:
            pick = next((t for t in remaining
                         if all(fk.ref_table in done or fk.ref_table == t.name for fk in t.fks)), None)
            if pick is None:
                pick = remaining[0]
                late = [fk for fk in pick.fks if fk.ref_table not in done and fk.ref_table != pick.name]
                pick.fks = [fk for fk in pick.fks if fk not in late]
                deferred += [(pick, fk) for fk in late]
            remaining.remove(pick)
            done.add(pick.name)
            ordered.append(pick)
        return ordered, deferred

    # ---------- output ----------

    @staticmethod
    def fk_clause(fk: ForeignKey) -> str:
        s = (f"FOREIGN KEY ({', '.join(quote(c) for c in fk.columns)}) "
             f"REFERENCES {quote(fk.ref_table)} ({', '.join(quote(c) for c in fk.ref_columns)})")
        return s + (f" ON DELETE {fk.on_delete}" if fk.on_delete else "")

    def render(self, tables: list[Table], deferred: list[tuple[Table, ForeignKey]]) -> str:
        out = ["-- PostgreSQL schema generated from a hand-drawn ER diagram by er2pg", ""]
        if self.drop_existing:
            out += [f"DROP TABLE IF EXISTS {quote(t.name)} CASCADE;" for t in reversed(tables)] + [""]
        index_names: set[str] = set()
        for t in tables:
            out += [f"-- {c}" for c in t.comments]
            width = max(len(quote(c.name)) for c in t.columns)
            twidth = max(len(c.type) for c in t.columns)
            lines = []
            for c in t.columns:
                parts = [quote(c.name).ljust(width), c.type.ljust(twidth)]
                if t.pk == [c.name]:
                    parts.append("PRIMARY KEY")
                elif c.not_null:
                    parts.append("NOT NULL")
                if c.unique:
                    parts.append("UNIQUE")
                lines.append(" ".join(parts).rstrip())
            if len(t.pk) > 1:
                lines.append(f"PRIMARY KEY ({', '.join(quote(c) for c in t.pk)})")
            lines += [f"UNIQUE ({', '.join(quote(c) for c in u)})" for u in t.uniques]
            lines += [self.fk_clause(fk) for fk in t.fks]
            out.append(f"CREATE TABLE {quote(t.name)} (")
            out.append(",\n".join("    " + l for l in lines))
            out += [");", ""]
        for t, fk in deferred:
            name = f"fk_{t.name}_{'_'.join(fk.columns)}"[:63]
            out += [f"ALTER TABLE {quote(t.name)} ADD CONSTRAINT {quote(name)}", f"    {self.fk_clause(fk)};", ""]
        if self.fk_indexes:
            idx = []
            for t in tables:
                for fk in t.fks + [f for tt, f in deferred if tt is t]:
                    covered = [t.pk] + t.uniques
                    if any(k[:len(fk.columns)] == fk.columns for k in covered):
                        continue
                    name = self.free_name(index_names, f"idx_{t.name}_{'_'.join(fk.columns)}"[:60])
                    index_names.add(name)
                    idx.append(f"CREATE INDEX {quote(name)} ON {quote(t.name)} ({', '.join(quote(c) for c in fk.columns)});")
            if idx:
                out += ["-- PostgreSQL does not index foreign key columns automatically"] + idx + [""]
        return "\n".join(out).rstrip() + "\n"


def compile_model(model: ERModel, drop_existing: bool = False, fk_indexes: bool = True) -> CompileResult:
    return Compiler(model, drop_existing, fk_indexes).compile()
