"""Cypher 查询模板。

包含索引创建、数据导入、常用查询等模板。
"""

# ==================== 索引创建 ====================

CREATE_ENTITY_TITLE_INDEX = """
CREATE INDEX entity_title IF NOT EXISTS
FOR (e:Entity) ON (e.title)
"""

CREATE_ENTITY_TYPE_INDEX = """
CREATE INDEX entity_type IF NOT EXISTS
FOR (e:Entity) ON (e.type)
"""

CREATE_ENTITY_COMPOSITE_INDEX = """
CREATE INDEX entity_title_type IF NOT EXISTS
FOR (e:Entity) ON (e.title, e.type)
"""

CREATE_ENTITY_ID_INDEX = """
CREATE INDEX entity_id IF NOT EXISTS
FOR (e:Entity) ON (e.id)
"""

ALL_INDEXES = [
    CREATE_ENTITY_TITLE_INDEX,
    CREATE_ENTITY_TYPE_INDEX,
    CREATE_ENTITY_COMPOSITE_INDEX,
    CREATE_ENTITY_ID_INDEX,
]

# ==================== 数据导入 ====================

# 导入实体（基础版本）
MERGE_ENTITIES = """
UNWIND $batch AS row
MERGE (e:Entity {title: row.title})
SET e.id = row.id,
    e.human_readable_id = row.human_readable_id,
    e.type = row.type,
    e.description = row.description,
    e.text_unit_ids = row.text_unit_ids,
    e.frequency = row.frequency,
    e.degree = row.degree
"""

MERGE_RELATIONSHIPS = """
UNWIND $batch AS row
MATCH (s:Entity {title: row.source})
MATCH (t:Entity {title: row.target})
MERGE (s)-[r:RELATED_TO]->(t)
SET r.id = row.id,
    r.human_readable_id = row.human_readable_id,
    r.description = row.description,
    r.weight = row.weight,
    r.combined_degree = row.combined_degree,
    r.text_unit_ids = row.text_unit_ids
"""

# 为不同类型的实体添加对应标签
ADD_COMPANY_LABEL = "MATCH (e:Entity {type: 'COMPANY'}) SET e:Company"
ADD_FINANCIAL_METRIC_LABEL = "MATCH (e:Entity {type: 'FINANCIALMETRIC'}) SET e:FinancialMetric"
ADD_TIME_PERIOD_LABEL = "MATCH (e:Entity {type: 'TIMEPERIOD'}) SET e:TimePeriod"
ADD_BUSINESS_DIMENSION_LABEL = "MATCH (e:Entity {type: 'BUSINESSDIMENSION'}) SET e:BusinessDimension"

ADD_TYPE_LABELS = [
    ADD_COMPANY_LABEL,
    ADD_FINANCIAL_METRIC_LABEL,
    ADD_TIME_PERIOD_LABEL,
    ADD_BUSINESS_DIMENSION_LABEL,
]

# 根据实体类型转换关系类型（分两步：先创建新关系，再删除旧关系）
CONVERT_REL_COMPANY_METRIC = """
MATCH (c:Company)-[r:RELATED_TO]->(m:FinancialMetric)
WHERE NOT (c)-[:HAS_METRIC]->(m)
CREATE (c)-[r2:HAS_METRIC]->(m)
SET r2 = properties(r)
"""

CONVERT_REL_METRIC_PERIOD = """
MATCH (m:FinancialMetric)-[r:RELATED_TO]->(t:TimePeriod)
WHERE NOT (m)-[:IN_PERIOD]->(t)
CREATE (m)-[r2:IN_PERIOD]->(t)
SET r2 = properties(r)
"""

CONVERT_REL_DIMENSION_METRIC = """
MATCH (d:BusinessDimension)-[r:RELATED_TO]->(m:FinancialMetric)
WHERE NOT (d)-[:CONTAINS_METRIC]->(m)
CREATE (d)-[r2:CONTAINS_METRIC]->(m)
SET r2 = properties(r)
"""

CONVERT_REL_DIMENSION_COMPANY = """
MATCH (d:BusinessDimension)-[r:RELATED_TO]->(c:Company)
WHERE NOT (d)-[:BELONGS_TO]->(c)
CREATE (d)-[r2:BELONGS_TO]->(c)
SET r2 = properties(r)
"""

CONVERT_REL_COMPANY_DIMENSION = """
MATCH (c:Company)-[r:RELATED_TO]->(d:BusinessDimension)
WHERE NOT (c)-[:OPERATES_IN]->(d)
CREATE (c)-[r2:OPERATES_IN]->(d)
SET r2 = properties(r)
"""

CONVERT_REL_COMPANY_COMPANY = """
MATCH (c1:Company)-[r:RELATED_TO]->(c2:Company)
WHERE NOT (c1)-[:RELATED_COMPANY]->(c2)
CREATE (c1)-[r2:RELATED_COMPANY]->(c2)
SET r2 = properties(r)
"""

# 删除已转换的RELATED_TO关系
DELETE_CONVERTED_RELATIONS = """
MATCH (a)-[r:RELATED_TO]->(b)
WHERE (a)-[:HAS_METRIC|IN_PERIOD|CONTAINS_METRIC|BELONGS_TO|OPERATES_IN|RELATED_COMPANY]->(b)
DELETE r
"""

CONVERT_RELATIONSHIP_TYPES = [
    CONVERT_REL_COMPANY_METRIC,
    CONVERT_REL_METRIC_PERIOD,
    CONVERT_REL_DIMENSION_METRIC,
    CONVERT_REL_DIMENSION_COMPANY,
    CONVERT_REL_COMPANY_DIMENSION,
    CONVERT_REL_COMPANY_COMPANY,
    DELETE_CONVERTED_RELATIONS,
]

# ==================== 统计查询 ====================

COUNT_ALL_NODES = "MATCH (n) RETURN count(n) AS count"

COUNT_ENTITIES = "MATCH (e:Entity) RETURN count(e) AS count"

COUNT_ENTITIES_BY_TYPE = """
MATCH (e:Entity)
RETURN e.type AS type, count(e) AS count
ORDER BY count DESC
"""

COUNT_RELATIONSHIPS = """
MATCH ()-[r:RELATED_TO]->()
RETURN count(r) AS count
"""

# ==================== 清理查询 ====================

DELETE_ALL = "MATCH (n) DETACH DELETE n"

DELETE_ENTITIES = "MATCH (e:Entity) DETACH DELETE e"

DROP_ALL_INDEXES = """
CALL db.indexes() YIELD name
WHERE name STARTS WITH 'entity_'
CALL db.index.drop(name) YIELD name AS dropped
RETURN dropped
"""

# ==================== 业务查询模板 ====================

# 查询某公司的所有财务指标
COMPANY_METRICS = """
MATCH (c:Entity {type: 'Company', title: $company})-[r:RELATED_TO]->(m:Entity {type: 'FinancialMetric'})
RETURN m.title AS metric, m.description AS description, r.weight AS relevance
ORDER BY r.weight DESC
"""

# 查询某指标的时间序列
METRIC_TIME_SERIES = """
MATCH (m:Entity {type: 'FinancialMetric'})-[r:RELATED_TO]->(t:Entity {type: 'TimePeriod'})
WHERE m.title CONTAINS $metric_keyword
RETURN m.title AS metric, t.title AS time_period, r.description AS context
ORDER BY t.title
"""

# 跨公司对比同一指标
CROSS_COMPANY_COMPARISON = """
MATCH (c:Entity {type: 'Company'})-[r1:RELATED_TO]->(m:Entity {type: 'FinancialMetric'})-[r2:RELATED_TO]->(t:Entity {type: 'TimePeriod'})
WHERE m.title CONTAINS $metric_keyword AND t.title CONTAINS $year
RETURN c.title AS company, m.title AS metric, m.description AS details, t.title AS period
ORDER BY c.title
"""

# 查询实体的所有关联
ENTITY_NEIGHBORS = """
MATCH (e:Entity {title: $title})-[r:RELATED_TO]-(neighbor:Entity)
RETURN neighbor.title AS neighbor, neighbor.type AS type,
       r.description AS relationship, r.weight AS weight
ORDER BY r.weight DESC
LIMIT $limit
"""

# 查询特定类型的所有实体
ENTITIES_BY_TYPE = """
MATCH (e:Entity {type: $type})
RETURN e.title AS title, e.description AS description, e.frequency AS frequency
ORDER BY e.frequency DESC
LIMIT $limit
"""

# 查询两个实体之间的路径
PATH_BETWEEN_ENTITIES = """
MATCH path = shortestPath((a:Entity {title: $source})-[:RELATED_TO*..5]-(b:Entity {title: $target}))
RETURN [n IN nodes(path) | n.title] AS path_nodes,
       [r IN relationships(path) | r.description] AS relationships
"""

# 抽样验证查询
SAMPLE_ENTITIES = """
MATCH (e:Entity)
RETURN e.title AS title, e.type AS type, e.description AS description
ORDER BY rand()
LIMIT $limit
"""

SAMPLE_RELATIONSHIPS = """
MATCH (s:Entity)-[r:RELATED_TO]->(t:Entity)
RETURN s.title AS source, t.title AS target, r.description AS description
ORDER BY rand()
LIMIT $limit
"""
