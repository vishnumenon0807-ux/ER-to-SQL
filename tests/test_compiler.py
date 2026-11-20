"""Compiler tests. Run with:  pytest

If DATABASE_URL points at a PostgreSQL server (and psycopg is installed), every
generated schema is also executed there inside a transaction that is rolled back.
"""
import json
import os
from pathlib import Path

import pytest

from app.compiler import compile_model, infer_type, normalise_type, snake
from app.mermaid import to_mermaid
from app.schema import ERModel

ROOT = Path(__file__).resolve().parent.parent


def model(d: dict) -> ERModel:
    return ERModel.model_validate(d)


def ent(name, *attrs, weak=False):
    out = []
    for a in attrs:
        if isinstance(a, str):
            a = {"name": a.lstrip("*"), "primary_key": a.startswith("*")}
        out.append(a)
    return {"name": name, "weak": weak, "attributes": out}


def rel(name, *parts, attrs=(), identifying=False):
    ps = [{"entity": e, "cardinality": c, "participation": p, "role": r} for e, c, p, r in
          [(x + ("partial", None))[:4] if len(x) < 4 else x for x in [tuple(p) + ("partial", None)[len(p) - 2:] for p in parts]]]
    return {"name": name, "identifying": identifying, "participants": ps,
            "attributes": [{"name": a} for a in attrs]}


COMPANY = json.loads((ROOT / "samples" / "company.json").read_text(encoding="utf-8"))

UNIVERSITY = {
    "entities": [ent("Student", "*Roll No", "Name", "Email"), ent("Course", "*Course Code", "Title", "Credits"),
                 ent("Instructor", "*ID", "Name")],
    "relationships": [rel("Enrolls", ("Student", "many"), ("Course", "many"), attrs=["Grade"]),
                      rel("Teaches", ("Instructor", "1"), ("Course", "N", "total")),
                      rel("Prerequisite", ("Course", "many"), ("Course", "many"))],
}

TERNARY = {
    "entities": [ent("Supplier", "*SNo"), ent("Part", "*PNo"), ent("Project", "*JNo")],
    "relationships": [rel("Supplies", ("Supplier", "many"), ("Part", "many"), ("Project", "many"), attrs=["Quantity"])],
}

MESSY = {  # reserved words, no keys, unknown entity, weak entity without an owner, chained weak entities
    "entities": [ent("User", "Name"), ent("Order", "*Order", "Date", {"name": "Total", "type": "decimal(10, 2)"},
                                         {"name": "Weird", "type": "blob; DROP TABLE x"}),
                 ent("Building", "*Code"), ent("Room", {"name": "Number", "partial_key": True}, weak=True),
                 ent("Seat", {"name": "Seat No", "partial_key": True}, weak=True), ent("Orphan", "X", weak=True)],
    "relationships": [rel("Places", ("User", "one"), ("Order", "many", "total")),
                      rel("Has", ("Building", "one"), ("Room", "many", "total"), identifying=True),
                      rel("Contains", ("Room", "one"), ("Seat", "many", "total"), identifying=True),
                      rel("Ghost", ("User", "one"), ("Nobody", "many"))],
}

ALL = {"company": COMPANY, "university": UNIVERSITY, "ternary": TERNARY, "messy": MESSY}


def test_names_and_types():
    assert snake("Dept No.") == "dept_no"
    assert snake("StudentID") == "student_id"
    assert snake("empName") == "emp_name"
    assert normalise_type("varchar2(50)") == "VARCHAR(50)"
    assert normalise_type("decimal(10, 2)") == "NUMERIC(10,2)"
    assert normalise_type("int); DROP TABLE x") is None
    assert infer_type("birth_date") == "DATE"
    assert infer_type("salary") == "NUMERIC(12,2)"


def test_one_to_many_puts_fk_on_many_side():
    sql = compile_model(model(COMPANY)).sql
    employee = sql.split("CREATE TABLE employee (")[1].split(");")[0]
    assert "dept_no" in employee and "NOT NULL" in employee            # total participation
    assert "supervisor_ssn" in employee                                  # recursive, uses the role name
    assert "FOREIGN KEY (supervisor_ssn) REFERENCES employee (ssn) ON DELETE SET NULL" in employee


def test_one_to_one_is_unique():
    sql = compile_model(model(COMPANY)).sql
    department = sql.split("CREATE TABLE department (")[1].split(");")[0]
    assert "UNIQUE (manager_ssn)" in department and "start_date" in department


def test_weak_entity_key():
    sql = compile_model(model(COMPANY)).sql
    assert "PRIMARY KEY (employee_ssn, dependent_name)" in sql
    assert "REFERENCES employee (ssn) ON DELETE CASCADE" in sql


def test_many_to_many_and_multivalued():
    sql = compile_model(model(COMPANY)).sql
    assert "CREATE TABLE works_on (" in sql and "PRIMARY KEY (employee_ssn, project_no)" in sql
    assert "CREATE TABLE employee_phone (" in sql and "PRIMARY KEY (employee_ssn, phone)" in sql
    assert "age" not in sql.split("CREATE TABLE employee (")[1].split(");")[0]  # derived, not stored


def test_cycle_is_broken_with_alter_table():
    assert "ALTER TABLE employee ADD CONSTRAINT" in compile_model(model(COMPANY)).sql


def test_ternary_and_recursive_many_to_many():
    assert "PRIMARY KEY (s_no, p_no, project_j_no)" in compile_model(model(TERNARY)).sql
    sql = compile_model(model(UNIVERSITY)).sql
    assert "PRIMARY KEY (course_code, prerequisite_code)" in sql


def test_messy_input_is_handled_with_warnings():
    r = compile_model(model(MESSY))
    assert 'CREATE TABLE "user"' in r.sql and '"order"' in r.sql
    assert "DROP TABLE x" not in r.sql
    assert "PRIMARY KEY (room_building_code, room_number, seat_no)" in r.sql   # weak entity owned by a weak entity
    text = " ".join(r.warnings)
    for expected in ("surrogate key", "unknown entity", "not a PostgreSQL type", "no owner"):
        assert expected in text


def test_deterministic():
    assert compile_model(model(COMPANY)).sql == compile_model(model(COMPANY)).sql


def test_loose_model_output_is_accepted():
    m = model({"entities": [{"name": "A", "attributes": None}], "relationships": None, "notes": None})
    assert compile_model(m).sql
    assert to_mermaid(m).startswith("erDiagram")


@pytest.mark.parametrize("name", list(ALL))
def test_runs_on_postgres(name):
    url = os.getenv("DATABASE_URL")
    psycopg = pytest.importorskip("psycopg") if url else None
    if not url:
        pytest.skip("DATABASE_URL not set")
    sql = compile_model(model(ALL[name]), drop_existing=True).sql
    with psycopg.connect(url) as conn:
        conn.execute("CREATE SCHEMA er2pg_test; SET search_path TO er2pg_test")
        conn.execute(sql)
        conn.rollback()
