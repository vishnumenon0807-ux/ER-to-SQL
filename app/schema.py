"""The ER model: the structured form a diagram is read into before any SQL is written.

Everything the vision model returns is parsed into these classes. The validators
are forgiving on purpose, because model output varies ("1", "N", "one", null lists).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


def _list(v):
    return [] if v is None else v


class Attribute(BaseModel):
    name: str
    type: Optional[str] = None          # only if a type is written on the diagram
    primary_key: bool = False           # underlined
    partial_key: bool = False           # dashed underline (weak entity discriminator)
    unique: bool = False
    nullable: bool = True
    multivalued: bool = False           # double oval
    derived: bool = False               # dashed oval
    components: list[str] = Field(default_factory=list)  # composite attribute parts

    _norm_components = field_validator("components", mode="before")(_list)

    @field_validator("primary_key", "partial_key", "unique", "multivalued", "derived", mode="before")
    @classmethod
    def _none_is_false(cls, v):
        return False if v is None else v

    @field_validator("nullable", mode="before")
    @classmethod
    def _none_is_true(cls, v):
        return True if v is None else v


class Entity(BaseModel):
    name: str
    weak: bool = False                  # double rectangle
    attributes: list[Attribute] = Field(default_factory=list)

    _norm_attributes = field_validator("attributes", mode="before")(_list)

    @field_validator("weak", mode="before")
    @classmethod
    def _none_is_false(cls, v):
        return False if v is None else v


class Participant(BaseModel):
    """One end of a relationship.

    cardinality answers: how many instances of THIS entity can be linked to a
    single instance of the entity at the other end? In "Department 1 --- N Employee",
    Department is "one" and Employee is "many".
    """
    entity: str
    cardinality: Literal["one", "many"] = "many"
    participation: Literal["total", "partial"] = "partial"   # total = double line / mandatory
    role: Optional[str] = None          # e.g. "supervisor" in a recursive relationship

    @field_validator("cardinality", mode="before")
    @classmethod
    def _norm_cardinality(cls, v):
        s = str(v or "many").strip().lower()
        return "one" if s in {"1", "one", "single", "0..1", "1..1", "(0,1)", "(1,1)"} else "many"

    @field_validator("participation", mode="before")
    @classmethod
    def _norm_participation(cls, v):
        s = str(v or "partial").strip().lower()
        return "total" if s in {"total", "mandatory", "full", "required"} else "partial"


class Relationship(BaseModel):
    name: str
    identifying: bool = False           # double diamond
    participants: list[Participant] = Field(default_factory=list)
    attributes: list[Attribute] = Field(default_factory=list)

    _norm_lists = field_validator("participants", "attributes", mode="before")(_list)

    @field_validator("identifying", mode="before")
    @classmethod
    def _none_is_false(cls, v):
        return False if v is None else v


class ERModel(BaseModel):
    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)   # anything the reader was unsure about

    _norm_lists = field_validator("entities", "relationships", "notes", mode="before")(_list)
