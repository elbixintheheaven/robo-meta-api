"""
Neo4j 벡터 검색 — K-AIR robo-data-text2sql/app/react/tools/build_sql_context_parts/neo4j.py 기반.
핵심 함수만 추출하여 독립 모듈로 구성.
"""
from __future__ import annotations

import os
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import ColumnCandidate, TableCandidate

# ---------------------------------------------------------------------------
# 검색 대상 벡터 인덱스/속성 — 환경변수로 오버라이드 가능.
# 기본값을 robo-data-catalog 인제스천이 실제로 채우는 필드(table_vec_index / Table.vector)로
# 둔다. 원본 K-AIR(text2sql 기동 벡터화) 환경에서는 아래 env 로 되돌릴 수 있다:
#   TABLE_VEC_INDEX=text_to_sql_table_vec_index
#   TABLE_VECTOR_PROP=text_to_sql_vector
# 두 필드 모두 text-embedding-3-small(1536) 로 생성되어 임베딩 공간이 호환된다.
# ---------------------------------------------------------------------------
_TEXT2SQL_TABLE_INDEX = os.getenv("TABLE_VEC_INDEX", "table_vec_index")
_TABLE_VECTOR_PROP = os.getenv("TABLE_VECTOR_PROP", "vector")


def _is_missing_vector_index_error(exc: Exception, *, index_name: str) -> bool:
    msg = str(exc or "")
    return ("no such vector schema index" in msg.lower()) and (index_name in msg)


# ---------------------------------------------------------------------------
# 테이블 벡터 검색 (K-AIR 원본)
# ---------------------------------------------------------------------------

async def search_tables_by_vector(
    session,
    *,
    embedding: List[float],
    k: int = 15,
    schema_filter: Optional[Sequence[str]] = None,
) -> Tuple[List[TableCandidate], str]:
    """Table.text_to_sql_vector 벡터 인덱스 검색 → fallback: cosine scan."""
    k = max(1, int(k))
    schema_filter_lower = [s.strip().lower() for s in (schema_filter or []) if str(s or "").strip()]

    cypher_index = f"""
    CALL db.index.vector.queryNodes($index_name, $k, $embedding)
    YIELD node, score
    WITH node, score
    WHERE node:Table AND node.{_TABLE_VECTOR_PROP} IS NOT NULL AND size(node.{_TABLE_VECTOR_PROP}) > 0
      AND COALESCE(node.text_to_sql_db_exists, true) = true
      AND ($schemas IS NULL OR toLower(COALESCE(node.schema,'')) IN $schemas)
    RETURN
      COALESCE(node.schema,'') AS schema,
      COALESCE(node.name,'') AS name,
      COALESCE(node.description,'') AS description,
      COALESCE(node.analyzed_description,'') AS analyzed_description,
      score AS score
    ORDER BY score DESC, schema ASC, name ASC
    LIMIT $k
    """
    try:
        res = await session.run(
            cypher_index,
            index_name=_TEXT2SQL_TABLE_INDEX,
            k=k,
            embedding=embedding,
            schemas=(schema_filter_lower or None),
        )
        rows = await res.data()
        out = [
            TableCandidate(
                schema=str(r.get("schema") or ""),
                name=str(r.get("name") or ""),
                description=str(r.get("description") or ""),
                analyzed_description=str(r.get("analyzed_description") or ""),
                score=float(r.get("score") or 0.0),
            )
            for r in rows
        ]
        return out, "text2sql_vec_index"
    except Exception as exc:
        if not _is_missing_vector_index_error(exc, index_name=_TEXT2SQL_TABLE_INDEX):
            print(f"[WARN] vector index query failed: {exc}")

    # Fallback: cosine similarity scan
    cypher_scan = f"""
    MATCH (t:Table)
    WHERE t.{_TABLE_VECTOR_PROP} IS NOT NULL AND size(t.{_TABLE_VECTOR_PROP}) > 0
      AND COALESCE(t.text_to_sql_db_exists, true) = true
      AND ($schemas IS NULL OR toLower(COALESCE(t.schema,'')) IN $schemas)
    WITH t, vector.similarity.cosine(t.{_TABLE_VECTOR_PROP}, $embedding) AS score
    RETURN
      COALESCE(t.schema,'') AS schema,
      COALESCE(t.name,'') AS name,
      COALESCE(t.description,'') AS description,
      COALESCE(t.analyzed_description,'') AS analyzed_description,
      score AS score
    ORDER BY score DESC, schema ASC, name ASC
    LIMIT $k
    """
    res = await session.run(
        cypher_scan,
        k=k,
        embedding=embedding,
        schemas=(schema_filter_lower or None),
    )
    rows = await res.data()
    out2 = [
        TableCandidate(
            schema=str(r.get("schema") or ""),
            name=str(r.get("name") or ""),
            description=str(r.get("description") or ""),
            analyzed_description=str(r.get("analyzed_description") or ""),
            score=float(r.get("score") or 0.0),
        )
        for r in rows
    ]
    return out2, "text2sql_vec_scan_fallback"


# ---------------------------------------------------------------------------
# 테이블 스키마 조회 (K-AIR 원본)
# ---------------------------------------------------------------------------

async def fetch_table_schemas(
    session,
    *,
    tables: Sequence[TableCandidate],
) -> List[Dict[str, Any]]:
    requested = []
    for t in tables:
        name = (t.name or "").strip()
        schema = (t.schema or "").strip()
        if not name:
            continue
        requested.append({"schema": schema.lower() if schema else None, "name": name.lower()})
    if not requested:
        return []

    cypher = """
    UNWIND $requested AS req
    MATCH (t:Table)
    WHERE (
      (t.name IS NOT NULL AND toLower(t.name) = req.name)
      OR (t.original_name IS NOT NULL AND toLower(t.original_name) = req.name)
    )
      AND (req.schema IS NULL OR (t.schema IS NOT NULL AND toLower(t.schema) = req.schema))
      AND COALESCE(t.text_to_sql_db_exists, true) = true
    WITH DISTINCT t
    OPTIONAL MATCH (t)-[:HAS_COLUMN]->(c:Column)
    WITH t, c
    ORDER BY c.name
    RETURN COALESCE(t.original_name, t.name) AS table_name,
           t.schema AS table_schema,
           t.description AS table_description,
           t.text_to_sql_table_type AS table_type,
           t.datasource AS datasource,
           collect({
               name: c.name,
               fqn: c.fqn,
               dtype: c.dtype,
               nullable: c.nullable,
               description: c.description,
               is_primary_key: c.is_primary_key,
               enum_values: c.enum_values,
               cardinality: c.cardinality
           }) AS columns
    ORDER BY table_schema, table_name
    """
    res = await session.run(cypher, requested=requested)
    records = await res.data()
    return [
        {
            "schema": str(r.get("table_schema") or ""),
            "name": str(r.get("table_name") or ""),
            "description": str(r.get("table_description") or ""),
            "table_type": str(r.get("table_type") or ""),
            "datasource": str(r.get("datasource") or ""),
            "columns": r.get("columns") or [],
        }
        for r in records
    ]


# ---------------------------------------------------------------------------
# FK 관계 조회 (K-AIR 원본)
# ---------------------------------------------------------------------------

async def fetch_fk_relationships(
    session,
    *,
    table_fqns: Sequence[str],
    limit: int = 30,
) -> List[Dict[str, Any]]:
    if not table_fqns:
        return []
    table_fqns_l = [str(x or "").strip().lower() for x in table_fqns if str(x or "").strip()]
    # 테이블 간 FK 관계 조회 — data-fabric(ddl_fk_sync)가 만드는 (:Table)-[:FK_TO_TABLE]->(:Table)
    # 관계를 사용한다. 이 관계는 sourceColumn/targetColumn 속성에 컬럼명을 보관한다.
    # (원본 K-AIR 의 컬럼 단위 (:Column)-[:fkTo]->(:Column) 와 레벨/이름이 다르므로 이쪽을 읽는다.)
    cypher = """
    MATCH (t1:Table)-[fk:FK_TO_TABLE]->(t2:Table)
    WHERE elementId(t1) <> elementId(t2)   // 자기참조(self-FK) 제외 — 조인그룹에 무의미
    WITH t1, t2, fk,
         (CASE WHEN t1.schema IS NOT NULL AND t1.schema <> '' THEN toLower(t1.schema) + '.' + toLower(t1.name) ELSE toLower(t1.name) END) AS fqn1,
         (CASE WHEN t2.schema IS NOT NULL AND t2.schema <> '' THEN toLower(t2.schema) + '.' + toLower(t2.name) ELSE toLower(t2.name) END) AS fqn2
    WHERE fqn1 IN $table_fqns AND fqn2 IN $table_fqns
    RETURN DISTINCT
           t1.name AS from_table,
           t1.schema AS from_schema,
           COALESCE(fk.sourceColumn, '') AS from_column,
           t2.name AS to_table,
           t2.schema AS to_schema,
           COALESCE(fk.targetColumn, '') AS to_column,
           COALESCE(fk.constraint, '') AS constraint_name
    ORDER BY from_schema, from_table, to_schema, to_table
    LIMIT $limit
    """
    res = await session.run(cypher, table_fqns=table_fqns_l, limit=int(limit))
    return await res.data()


# ---------------------------------------------------------------------------
# FK 부재 시 조인 후보 추론 (온톨로지 fallback)
# - rwis 등 원천 테이블은 FK 가 설정돼 있지 않아 join_groups 가 비는 문제를 보완.
# - 1순위: DATA_FLOWS_TO (ETL 데이터 흐름/리니지) — 테이블 간 의미 연결.
# - 2순위: 식별자성 공유 컬럼 (동일 컬럼명 + PK 또는 *_SN/TAG/ID/CODE/KEY/NO 패턴).
# 반환 형식은 fetch_fk_relationships 와 동일 키 + via/confidence 를 추가해
# decision_service 의 동일 Union-Find 로직에서 그대로 소비할 수 있게 한다.
# ---------------------------------------------------------------------------

async def fetch_lineage_relationships(
    session,
    *,
    table_fqns: Sequence[str],
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """DATA_FLOWS_TO(데이터 흐름/리니지) 관계로 후보 테이블 간 조인 후보 추론."""
    if not table_fqns:
        return []
    table_fqns_l = [str(x or "").strip().lower() for x in table_fqns if str(x or "").strip()]
    cypher = """
    MATCH (t1:Table)-[r:DATA_FLOWS_TO]->(t2:Table)
    WHERE elementId(t1) <> elementId(t2)
    WITH t1, t2,
         (CASE WHEN t1.schema IS NOT NULL AND t1.schema <> '' THEN toLower(t1.schema) + '.' + toLower(t1.name) ELSE toLower(t1.name) END) AS fqn1,
         (CASE WHEN t2.schema IS NOT NULL AND t2.schema <> '' THEN toLower(t2.schema) + '.' + toLower(t2.name) ELSE toLower(t2.name) END) AS fqn2
    WHERE fqn1 IN $table_fqns AND fqn2 IN $table_fqns
    RETURN DISTINCT
           t1.name AS from_table,
           t1.schema AS from_schema,
           '' AS from_column,
           t2.name AS to_table,
           t2.schema AS to_schema,
           '' AS to_column,
           'data_flow' AS via,
           0.7 AS confidence
    ORDER BY from_schema, from_table, to_schema, to_table
    LIMIT $limit
    """
    res = await session.run(cypher, table_fqns=table_fqns_l, limit=int(limit))
    return await res.data()


async def fetch_shared_column_joins(
    session,
    *,
    table_fqns: Sequence[str],
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """식별자성 공유 컬럼(동일 컬럼명)으로 후보 테이블 간 조인 후보 추론.

    노이즈 방지: PK 이거나 컬럼명이 식별자 패턴(*_SN/TAGSN/_ID/CODE/_NO/KEY/TAG)인
    컬럼만 사용. fqn1<fqn2 로 무방향 한쪽만 생성.
    """
    if not table_fqns:
        return []
    table_fqns_l = [str(x or "").strip().lower() for x in table_fqns if str(x or "").strip()]
    # 성능: 먼저 후보 Table 노드(≤topk)만 바인딩한 뒤 그 컬럼만 매칭한다.
    # (컬럼 전체 카테시안을 먼저 만들면 수백만 쌍으로 폭발하므로 금지.)
    cypher = """
    MATCH (t1:Table)
    WITH t1, (CASE WHEN t1.schema IS NOT NULL AND t1.schema <> '' THEN toLower(t1.schema) + '.' + toLower(t1.name) ELSE toLower(t1.name) END) AS fqn1
    WHERE fqn1 IN $table_fqns
    MATCH (t2:Table)
    WITH t1, fqn1, t2, (CASE WHEN t2.schema IS NOT NULL AND t2.schema <> '' THEN toLower(t2.schema) + '.' + toLower(t2.name) ELSE toLower(t2.name) END) AS fqn2
    WHERE fqn2 IN $table_fqns AND fqn1 < fqn2
    MATCH (t1)-[:HAS_COLUMN]->(c1:Column)
    WHERE c1.name IS NOT NULL
      AND (c1.is_primary_key = true OR toUpper(c1.name) =~ '.*(TAGSN|_SN|_ID|CODE|_NO|KEY|TAG).*')
    MATCH (t2)-[:HAS_COLUMN]->(c2:Column)
    WHERE c2.name IS NOT NULL AND toUpper(c2.name) = toUpper(c1.name)
    RETURN DISTINCT
           t1.name AS from_table,
           t1.schema AS from_schema,
           c1.name AS from_column,
           t2.name AS to_table,
           t2.schema AS to_schema,
           c2.name AS to_column,
           'shared_column' AS via,
           0.5 AS confidence
    ORDER BY from_schema, from_table, to_schema, to_table
    LIMIT $limit
    """
    res = await session.run(cypher, table_fqns=table_fqns_l, limit=int(limit))
    return await res.data()


# ---------------------------------------------------------------------------
# 테이블 컬럼 중 앵커 매칭 컬럼 조회 (K-AIR 원본)
# ---------------------------------------------------------------------------

async def fetch_anchor_columns(
    session,
    *,
    tables: Sequence[TableCandidate],
    keywords_lower: Sequence[str],
    per_table_limit: int = 10,
) -> List[ColumnCandidate]:
    requested = []
    for t in tables:
        name = (t.name or "").strip()
        schema = (t.schema or "").strip()
        if not name:
            continue
        requested.append({"schema": schema.lower() if schema else None, "name": name.lower()})
    if not requested:
        return []

    kws = [str(k or "").strip().lower() for k in keywords_lower if str(k or "").strip()][:20]
    if not kws:
        return []

    cypher = """
    UNWIND $requested AS req
    MATCH (t:Table)-[:HAS_COLUMN]->(c:Column)
    WHERE (
      (t.name IS NOT NULL AND toLower(t.name) = req.name)
      OR (t.original_name IS NOT NULL AND toLower(t.original_name) = req.name)
    )
      AND (req.schema IS NULL OR (t.schema IS NOT NULL AND toLower(t.schema) = req.schema))
      AND (
        any(kw IN $kws WHERE
          (c.name IS NOT NULL AND toLower(c.name) CONTAINS kw)
          OR (c.description IS NOT NULL AND toLower(c.description) CONTAINS kw)
        )
      )
    WITH req, t, c
    ORDER BY c.name
    WITH req, t, collect(c)[0..$per_table_limit] AS cols
    UNWIND cols AS c
    RETURN COALESCE(t.schema,'') AS table_schema,
           COALESCE(t.original_name, t.name) AS table_name,
           c.name AS name,
           c.dtype AS dtype,
           c.description AS description
    ORDER BY table_schema, table_name, name
    """
    res = await session.run(
        cypher, requested=requested, kws=kws, per_table_limit=int(per_table_limit)
    )
    rows = await res.data()
    return [
        ColumnCandidate(
            table_schema=str(r.get("table_schema") or ""),
            table_name=str(r.get("table_name") or ""),
            name=str(r.get("name") or ""),
            dtype=str(r.get("dtype") or ""),
            description=str(r.get("description") or ""),
            score=0.5,
        )
        for r in rows
    ]
