import hashlib

import hashlib

from pydantic import BaseModel, Field, model_validator, model_validator
from typing import Dict, Any, List, Optional
from datetime import datetime


class Entity(BaseModel):
    stable_id: str
    type: str
    canonical_name: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)


class Relation(BaseModel):
    from_entity_id: str
    to_entity_id: str
    relation_type: str
    confidence: float = 1.0
    properties: Dict[str, Any] = Field(default_factory=dict)
    source_doc_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)


class Evidence(BaseModel):
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None
    entity_refs: List[str] = Field(default_factory=list)
    relation_refs: List[str] = Field(default_factory=list)


class LTMNode(BaseModel):
    topic: str
    version: int = 1
    conclusion: str
    conditions: List[str] = Field(default_factory=list)
    confidence: float = 0.5
    sources: List[str] = Field(default_factory=list)
    source_chunk_ids: List[str] = Field(default_factory=list)
    owner_id: Optional[str] = None
    session_id: Optional[str] = None
    visibility: Optional[str] = None
    source_type: str = "long_term_memory"
    source_id: Optional[str] = None
    properties: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)

    @model_validator(mode="after")
    def validate_scope(self):
        if self.visibility not in (None, "private", "shared", "global"):
            raise ValueError("visibility must be private, shared, global or omitted")
        if self.visibility == "private" and not self.owner_id:
            raise ValueError("private LTM records require owner_id")
        if self.owner_id and self.visibility is None:
            raise ValueError("scoped LTM records require visibility")
        return self

    @property
    def topic_version(self) -> str:
        if not self.owner_id and not self.visibility:
            return f"{self.topic}_v{self.version}"
        scope = "|".join((self.visibility or "", self.owner_id or "", self.session_id or ""))
        scope_id = hashlib.sha256(scope.encode()).hexdigest()[:16]
        return f"{scope_id}::{self.topic}_v{self.version}"

    @model_validator(mode="after")
    def validate_scope(self):
        if self.visibility not in (None, "private", "shared", "global"):
            raise ValueError("visibility must be private, shared, global or omitted")
        if self.visibility == "private" and not self.owner_id:
            raise ValueError("private LTM records require owner_id")
        if self.owner_id and self.visibility is None:
            raise ValueError("scoped LTM records require visibility")
        return self

    @property
    def topic_version(self) -> str:
        if not self.owner_id and not self.visibility:
            return f"{self.topic}_v{self.version}"
        scope = "|".join((self.visibility or "", self.owner_id or "", self.session_id or ""))
        scope_id = hashlib.sha256(scope.encode()).hexdigest()[:16]
        return f"{scope_id}::{self.topic}_v{self.version}"
