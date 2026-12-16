import json
import logging
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from constants import NEO4J_BOLT_URL, NEO4J_AUTH
from schemas.graph import Entity, Relation, LTMNode
from neo4j import GraphDatabase, Query

logger = logging.getLogger(__name__)

_RELATION_NODES_QUERY = (
    "MERGE (a:Entity {stable_id: $from_id}) "
    "MERGE (b:Entity {stable_id: $to_id})"
)
_RELATION_MERGE_QUERY = (
    "MATCH (a:Entity {stable_id: $from_id}), (b:Entity {stable_id: $to_id}) "
    "CALL apoc.merge.relationship(a, $relation_type, {}, {confidence: $confidence, source_doc_id: $source_doc_id, created_at: $created_at}, b) "
    "YIELD rel "
    "CALL apoc.create.setRelProperties(rel, keys($properties), [k in keys($properties) | $properties[k]]) YIELD rel as r "
    "RETURN r"
)
_SUBGRAPH_QUERY = (
    "MATCH (start:Entity {stable_id: $entity_id}) "
    "CALL apoc.path.subgraphAll(start, {maxLevel: $hops}) "
    "YIELD nodes, relationships "
    "RETURN nodes, relationships"
)
_LTM_MERGE_QUERY = (
    "MERGE (l:LTMNode {topic_version: $topic_version}) "
    "SET l.topic = $topic, "
    "    l.version = $version, "
    "    l.conclusion = $conclusion, "
    "    l.conditions = $conditions, "
    "    l.confidence = $confidence, "
    "    l.sources = $sources, "
    "    l.source_chunk_ids = $source_chunk_ids, "
    "    l.source_message_ids = $source_message_ids, "
    "    l.owner_id = $owner_id, "
    "    l.session_id = $session_id, "
    "    l.visibility = $visibility, "
    "    l.source_type = $source_type, "
    "    l.source_id = $source_id, "
    "    l.status = $status, "
    "    l.supersedes_id = $supersedes_id, "
    "    l.importance = $importance, "
    "    l.expires_at = $expires_at, "
    "    l.permanent = $permanent, "
    "    l.properties = $properties, "
    "    l.created_at = $created_at, "
    "    l.updated_at = $updated_at "
    "RETURN l.topic_version"
)


def _ensure_relation_nodes(tx, relation: Relation) -> None:
    tx.run(
        _RELATION_NODES_QUERY,
        from_id=relation.from_entity_id,
        to_id=relation.to_entity_id,
    )


def _ltm_params(ltm: LTMNode, topic_version: str) -> Dict[str, Any]:
    return {
        "topic_version": topic_version,
        "topic": ltm.topic,
        "version": ltm.version,
        "conclusion": ltm.conclusion,
        "conditions": ltm.conditions,
        "confidence": ltm.confidence,
        "sources": ltm.sources,
        "source_chunk_ids": ltm.source_chunk_ids,
        "source_message_ids": ltm.source_message_ids,
        "owner_id": ltm.owner_id,
        "session_id": ltm.session_id or "",
        "visibility": ltm.visibility,
        "source_type": ltm.source_type,
        "source_id": ltm.source_id,
        "status": ltm.status,
        "supersedes_id": ltm.supersedes_id,
        "importance": ltm.importance,
        "expires_at": ltm.expires_at.isoformat() if ltm.expires_at else None,
        "permanent": ltm.permanent,
        "properties": json.dumps(ltm.properties, ensure_ascii=False),
        "created_at": ltm.created_at.isoformat(),
        "updated_at": ltm.updated_at.isoformat(),
    }


class Neo4jRepository:
    def __init__(self):
        uri = NEO4J_BOLT_URL
        auth_env = NEO4J_AUTH
        if not auth_env or "/" not in auth_env:
            raise ValueError(
                f"Invalid NEO4J_AUTH format: {auth_env}. Expected 'user/password'."
            )
        parts = auth_env.split("/")
        user = parts[0]
        password = parts[1]

        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def is_empty(self) -> bool:
        """Check if the database has any Entity nodes"""
        try:
            with self.driver.session() as session:
                result = session.run("MATCH (n:Entity) RETURN count(n) AS count")
                record = result.single()
                return record["count"] == 0 if record else True
        except Exception as e:
            logger.error(f"Error checking if Neo4j is empty: {e}")
            return True

    def merge_entity(self, entity: Entity):
        """Idempotent merge of an entity node"""
        with self.driver.session() as session:
            session.execute_write(self._merge_entity_tx, entity)

    @staticmethod
    def _merge_entity_tx(tx, entity: Entity):
        query = (
            "MERGE (e:Entity {stable_id: $stable_id}) "
            "SET e.type = $type, "
            "    e.canonical_name = $canonical_name, "
            "    e.created_at = $created_at "
            "WITH e "
            "CALL apoc.create.setProperties(e, keys($properties), [k in keys($properties) | $properties[k]]) YIELD node "
            "RETURN node"
        )
        tx.run(
            query,
            stable_id=entity.stable_id,
            type=entity.type,
            canonical_name=entity.canonical_name,
            created_at=entity.created_at.isoformat(),
            properties=entity.properties,
        )

    def merge_relation(self, relation: Relation):
        """Idempotent merge of a relationship between entities"""
        with self.driver.session() as session:
            session.execute_write(self._merge_relation_tx, relation)

    @staticmethod
    def _merge_relation_tx(tx, relation: Relation):
        _ensure_relation_nodes(tx, relation)
        tx.run(
            _RELATION_MERGE_QUERY,
            from_id=relation.from_entity_id,
            to_id=relation.to_entity_id,
            relation_type=relation.relation_type,
            confidence=relation.confidence,
            source_doc_id=relation.source_doc_id,
            created_at=relation.created_at.isoformat(),
            properties=relation.properties,
        )

    def query_subgraph(self, entity_id: str, hops: int = 2) -> Dict[str, Any]:
        """Retrieve N-hop subgraph around an entity"""
        with self.driver.session() as session:
            return session.execute_read(self._query_subgraph_tx, entity_id, hops)

    @staticmethod
    def _query_subgraph_tx(tx, entity_id: str, hops: int) -> Dict[str, Any]:
        result = tx.run(_SUBGRAPH_QUERY, entity_id=entity_id, hops=hops)
        record = result.single()
        if not record:
            return {"nodes": [], "edges": []}
        return {
            "nodes": Neo4jRepository._subgraph_nodes(record),
            "edges": Neo4jRepository._subgraph_edges(record),
        }

    @staticmethod
    def _subgraph_nodes(record) -> List[Dict[str, Any]]:
        return [dict(node) for node in record["nodes"]]

    @staticmethod
    def _subgraph_edges(record) -> List[Dict[str, Any]]:
        edges = []
        for rel in record["relationships"]:
            edges.append(
                {
                    "from": rel.start_node["stable_id"],
                    "to": rel.end_node["stable_id"],
                    "type": rel.type,
                    "properties": dict(rel),
                }
            )
        return edges

    def find_entities_by_name(self, name: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Search entities by canonical name (fuzzy match)"""
        with self.driver.session() as session:
            query = (
                "MATCH (e:Entity) "
                "WHERE e.canonical_name CONTAINS $name OR e.stable_id CONTAINS $name "
                "RETURN e LIMIT $limit"
            )
            result = session.run(query, name=name, limit=limit)
            return [dict(record["e"]) for record in result]

    def save_ltm(self, ltm: LTMNode) -> str:
        """Save or update an LTM node, returns the topic_version key"""
        topic_version = ltm.topic_version
        with self.driver.session() as session:
            session.execute_write(self._save_ltm_tx, ltm, topic_version)
        return topic_version

    @staticmethod
    def _save_ltm_tx(tx, ltm: LTMNode, topic_version: str):
        tx.run(_LTM_MERGE_QUERY, **_ltm_params(ltm, topic_version))

    def count_ltm_nodes(self) -> int:
        with self.driver.session() as session:
            result = session.run("MATCH (l:LTMNode) RETURN count(l) AS total")
            record = result.single()
            return int(record["total"]) if record else 0

    def list_concepts(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self.driver.session() as session:
            query = (
                "MATCH (e:Entity) "
                "WHERE toLower(e.type) = 'concept' "
                "RETURN e.canonical_name AS name, e.stable_id AS stable_id "
                "LIMIT $limit"
            )
            result = session.run(query, limit=limit)
            return [dict(record) for record in result]

    def find_chunk_ids_by_concepts(self, terms: List[str], limit: int = 100) -> List[str]:
        """Resolve concept terms to the chunk ids that describe them."""
        if not terms:
            return []
        with self.driver.session() as session:
            query = (
                "MATCH (c:Chunk)-[:DESCRIBES]->(e) "
                "WHERE (e:Entity OR e:Concept) "
                "  AND (toLower(e.type) = 'concept' OR e:Concept) "
                "  AND size(e.canonical_name) >= 2 "
                "  AND any(term IN $terms WHERE toLower(term) CONTAINS toLower(e.canonical_name)) "
                "RETURN DISTINCT c.chunk_id AS chunk_id "
                "LIMIT $limit"
            )
            result = session.run(query, terms=list(terms), limit=int(limit))
            return [record["chunk_id"] for record in result if record["chunk_id"]]

    def delete_document_graph(self, doc_id: str) -> int:
        """Remove chunk pointers and their relationships for a document."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (c:Chunk {doc_id: $doc_id}) "
                "WITH collect(c) AS chunks, count(c) AS total "
                "FOREACH (chunk IN chunks | DETACH DELETE chunk) "
                "RETURN total",
                doc_id=doc_id,
            )
            record = result.single()
            return int(record["total"]) if record else 0


    @staticmethod
    def _ltm_scope_filter(owner_id, session_id, visibility):
        if owner_id and session_id is None:
            session_id = ""
        if owner_id is None and session_id is None and visibility is None:
            return "l.owner_id IS NULL AND l.visibility IS NULL"
        if visibility == "global":
            return "l.owner_id IS NULL AND l.visibility = 'global' AND coalesce(l.session_id, '') = ''"
        if visibility == "shared" or visibility == "private" and not owner_id:
            return "1 = 0"
        return (
            "($owner_id IS NULL OR l.owner_id = $owner_id) "
            "AND ($visibility IS NULL OR l.visibility = $visibility) "
            "AND ($session_id IS NULL OR coalesce(l.session_id, '') = $session_id)"
        )

    def get_ltm_by_topic(self, topic: str, owner_id: Optional[str] = None, session_id: Optional[str] = None, visibility: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all versions of LTM nodes for a topic"""
        with self.driver.session() as session:
            scope_filter = self._ltm_scope_filter(owner_id, session_id, visibility)
            query = (
                "MATCH (l:LTMNode) "
                "WHERE l.topic = $topic AND " + scope_filter + " "
                "RETURN l ORDER BY l.version DESC"
            )
            result = session.run(query, topic=topic, owner_id=owner_id, session_id=session_id, visibility=visibility)
            return [dict(record["l"]) for record in result]

    def get_ltm_by_topic_version(
        self, topic: str, version: int, owner_id: Optional[str] = None,
        session_id: Optional[str] = None, visibility: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Get specific version of LTM node"""
        with self.driver.session() as session:
            scope_filter = self._ltm_scope_filter(owner_id, session_id, visibility)
            query = (
                "MATCH (l:LTMNode) "
                "WHERE l.topic = $topic AND l.version = $version AND " + scope_filter + " "
                "RETURN l"
            )
            result = session.run(query, topic=topic, version=version, owner_id=owner_id, session_id=session_id, visibility=visibility)
            record = result.single()
            return dict(record["l"]) if record else None

    def get_latest_ltm(self, topic: str, owner_id: Optional[str] = None, session_id: Optional[str] = None, visibility: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Get the latest version of LTM for a topic"""
        with self.driver.session() as session:
            scope_filter = self._ltm_scope_filter(owner_id, session_id, visibility)
            query = (
                "MATCH (l:LTMNode) "
                "WHERE l.topic = $topic AND " + scope_filter + " "
                "RETURN l ORDER BY l.version DESC LIMIT 1"
            )
            result = session.run(query, topic=topic, owner_id=owner_id, session_id=session_id, visibility=visibility)
            record = result.single()
            return dict(record["l"]) if record else None

    def link_episodic_to_ltm(self, chunk_id: str, ltm_topic_version: str):
        """Create relationship from episodic chunk to LTM node"""
        with self.driver.session() as session:
            query = (
                "MATCH (c:Chunk {chunk_id: $chunk_id}) "
                "MATCH (l:LTMNode {topic_version: $ltm_topic_version}) "
                "MERGE (c)-[:EVOLVED_TO]->(l)"
            )
            session.run(query, chunk_id=chunk_id, ltm_topic_version=ltm_topic_version)

    def get_episodic_for_ltm(self, ltm_topic_version: str) -> List[Dict[str, Any]]:
        """Get all episodic chunks that evolved into this LTM"""
        with self.driver.session() as session:
            query = (
                "MATCH (c:Chunk)-[:EVOLVED_TO]->(l:LTMNode {topic_version: $topic_version}) "
                "RETURN c"
            )
            result = session.run(query, topic_version=ltm_topic_version)
            return [dict(record["c"]) for record in result]

    def create_ltm_version_relation(
        self,
        old_topic_version: str,
        new_topic_version: str,
        relation_types=None,
    ):
        relation_types = relation_types or ("SUPERSEDED_BY",)
        self._validate_relation_types(relation_types)
        with self.driver.session() as session:
            session.execute_write(
                self._create_version_relations_tx,
                old_topic_version,
                new_topic_version,
                tuple(relation_types),
            )

    @staticmethod
    def _validate_relation_types(relation_types):
        allowed = {
            "NEXT_VERSION",
            "PREV_VERSION",
            "SUPERSEDES",
            "DERIVED_FROM",
            "SUPERSEDED_BY",
        }
        invalid = set(relation_types) - allowed
        if invalid:
            raise ValueError(f"unsupported LTM relation types: {sorted(invalid)}")

    @staticmethod
    def _create_version_relations_tx(tx, old_version, new_version, relation_types):
        directions = {
            "NEXT_VERSION": (old_version, new_version),
            "PREV_VERSION": (new_version, old_version),
            "SUPERSEDES": (new_version, old_version),
            "DERIVED_FROM": (new_version, old_version),
            "SUPERSEDED_BY": (old_version, new_version),
        }
        for relation_type in relation_types:
            source, target = directions[relation_type]
            tx.run(
                f"MATCH (a:LTMNode {{topic_version: $source}}) "
                f"MATCH (b:LTMNode {{topic_version: $target}}) "
                f"MERGE (a)-[:{relation_type}]->(b)",
                source=source,
                target=target,
            )

    def get_ltm_versions_chain(self, topic: str, owner_id: Optional[str] = None, session_id: Optional[str] = None, visibility: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get version chain for a topic with supersedes relationships"""
        if owner_id and session_id is None:
            session_id = ""
        with self.driver.session() as session:
            scope_filter = self._ltm_scope_filter(owner_id, session_id, visibility)
            query = (
                "MATCH (l:LTMNode {topic: $topic}) "
                f"WHERE {scope_filter} "
                "OPTIONAL MATCH (l)-[:SUPERSEDED_BY]->(next:LTMNode) "
                "RETURN l, next "
                "ORDER BY l.version DESC"
            )
            result = session.run(query, topic=topic, owner_id=owner_id, session_id=session_id, visibility=visibility)
            versions = []
            for record in result:
                node = dict(record["l"])
                node["superseded_by"] = (
                    dict(record["next"])["topic_version"] if record["next"] else None
                )
                versions.append(node)
            return versions

    def search_ltm_by_conclusion(
        self, query_text: str, limit: int = 5, owner_id: Optional[str] = None,
        session_id: Optional[str] = None, visibility: Optional[str] = None,
        timeout_seconds: float = 1.5,
    ) -> List[Dict[str, Any]]:
        terms = list(dict.fromkeys(term for term in query_text.split() if len(term) >= 2))[:8]
        if not terms:
            return []
        with self.driver.session() as session:
            scope_filter = self._ltm_scope_filter(owner_id, session_id, visibility)
            if owner_id and visibility == "private":
                scope_filter = (
                    "l.owner_id = $owner_id AND l.visibility = 'private' "
                    "AND (coalesce(l.session_id, '') = $session_id OR coalesce(l.session_id, '') = '')"
                )
            query = (
                "MATCH (l:LTMNode) "
                "WHERE any(term IN $terms WHERE l.conclusion CONTAINS term OR l.topic CONTAINS term) "
                "AND coalesce(l.status, 'active') = 'active' "
                "AND (l.expires_at IS NULL OR l.expires_at >= $now) "
                "AND " + scope_filter + " "
                "RETURN l ORDER BY l.confidence DESC LIMIT $limit"
            )
            result = session.run(
                Query(query, timeout=timeout_seconds),
                terms=terms, limit=max(1, min(limit, 10)),
                owner_id=owner_id, session_id=session_id or "", visibility=visibility,
                now=datetime.now(timezone.utc).isoformat(),
            )
            return [dict(record["l"]) for record in result]

    def delete_ltm_scope(self, owner_id: str, session_id: str) -> int:
        if not owner_id or not session_id:
            raise ValueError("owner_id and session_id are required")
        query = (
            "MATCH (l:LTMNode {owner_id: $owner_id, session_id: $session_id, "
            "visibility: 'private', source_type: 'long_term_memory'}) "
            "DETACH DELETE l"
        )
        with self.driver.session() as session:
            result = session.run(query, owner_id=owner_id, session_id=session_id)
            summary = result.consume()
            return int(summary.counters.nodes_deleted)

    def delete_ltm_memory_ids(self, owner_id: str, memory_ids: List[str]) -> int:
        ids = list(dict.fromkeys(memory_id for memory_id in memory_ids if memory_id))
        if not owner_id or not ids:
            return 0
        query = (
            "MATCH (l:LTMNode) "
            "WHERE l.owner_id = $owner_id AND l.visibility = 'private' "
            "AND l.source_type = 'long_term_memory' AND l.source_id IN $memory_ids "
            "DETACH DELETE l"
        )
        with self.driver.session() as session:
            result = session.run(query, owner_id=owner_id, memory_ids=ids)
            summary = result.consume()
            return int(summary.counters.nodes_deleted)

    def delete_ltm(self, topic: str, version: int) -> bool:
        """Delete a specific LTM version"""
        with self.driver.session() as session:
            topic_version = f"{topic}_v{version}"
            result = session.run(
                "MATCH (l:LTMNode {topic_version: $topic_version}) "
                "DETACH DELETE l RETURN count(*) as deleted",
                topic_version=topic_version,
            )
            record = result.single()
            return record["deleted"] > 0 if record else False
