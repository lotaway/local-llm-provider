import os
from datetime import datetime

import pytest

from repositories.neo4j_repository import Neo4jRepository
from schemas.graph import Entity, Relation


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("NEO4J_BOLT_URL", "").strip(),
        reason="NEO4J_BOLT_URL must be explicitly configured for Neo4j integration",
    ),
]


async def test_neo4j():
    repo = Neo4jRepository()
    suffix = os.urandom(8).hex()
    first_id = f"pytest-{suffix}-a"
    second_id = f"pytest-{suffix}-b"

    try:
        first = Entity(
            stable_id=first_id,
            type="Test",
            canonical_name=f"Pytest Node A {suffix}",
            properties={"val": 1},
        )
        second = Entity(
            stable_id=second_id,
            type="Test",
            canonical_name=f"Pytest Node B {suffix}",
            properties={"val": 2},
        )
        repo.merge_entity(first)
        repo.merge_entity(second)
        repo.merge_relation(
            Relation(
                from_entity_id=first_id,
                to_entity_id=second_id,
                relation_type="TESTS",
                confidence=0.8,
                properties={"how": "pytest"},
            )
        )

        subgraph = repo.query_subgraph(first_id, hops=1)
        matches = repo.find_entities_by_name(f"Pytest Node A {suffix}")

        assert len(subgraph["nodes"]) == 2
        assert len(subgraph["edges"]) == 1
        assert any(item["stable_id"] == first_id for item in matches)
    finally:
        with repo.driver.session() as session:
            session.run(
                "MATCH (n:Entity) WHERE n.stable_id IN $ids DETACH DELETE n",
                ids=[first_id, second_id],
            )
        repo.close()
