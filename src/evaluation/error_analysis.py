"""检索错误分析模块。

分析检索错误的类型：
- temporal_confusion: 时间混淆（相同主题，不同时间维度）
- entity_confusion: 主体混淆（相同指标，不同公司/主体）
- semantic_confusion: 语义混淆（表面关键词重叠，实际语义不相关）

使用正则表达式和启发式规则进行分类，不依赖外部 LLM。
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
QUARTER_RE = re.compile(r"\bQ([1-4])(?:\s*(?:FY\s*)?(\d{2,4}))?\b", re.IGNORECASE)
FY_RE = re.compile(r"\bFY\s*(\d{2,4})\b", re.IGNORECASE)
YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*[-/]\s*((?:19|20)\d{2})\b")

ENTITY_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd",
    "limited", "plc", "group", "holdings", "holding", "sa", "nv", "ag", "llc",
}

METRIC_ACRONYMS = {
    "EPS", "ROE", "ROA", "CPI", "PPI", "GDP", "YOY", "QOQ", "TTM",
    "PE", "PB", "PS", "EV", "EBITDA", "NAV", "DCF", "CEO", "CFO", "COO",
}

STOPWORDS = {
    "what", "is", "the", "in", "of", "for", "to", "and", "a", "an", "on", "at",
    "by", "from", "was", "were", "are", "as", "during", "amount", "total",
    "did", "does", "do", "please", "provide", "show", "how", "much", "which",
    "that", "this", "these", "those", "be", "been", "being", "have", "has",
    "had", "having", "will", "would", "could", "should", "may", "might",
    "shall", "can", "must", "its", "it", "they", "them", "their", "we", "our",
    "you", "your", "he", "she", "his", "her", "than", "then", "when", "where",
    "why", "if", "or", "but", "not", "no", "so", "such", "only", "also",
    "any", "all", "each", "every", "both", "either", "neither", "other",
    "same", "different", "more", "most", "less", "least", "very", "just",
    "about", "above", "below", "between", "into", "through", "during",
    "before", "after", "over", "under", "again", "further", "once",
}

CAP_ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z&]*(?:\s+[A-Z][A-Za-z&]*){0,4})\b")
TICKER_RE_ENTITY = re.compile(r"\b[A-Z]{2,5}\b")


@dataclass
class TestSample:
    """测试样本。"""
    query: str
    pos: list[str]
    neg: list[str]


@dataclass
class SampleResult:
    """单个样本的评估结果。"""
    query: str
    rank: int
    similarity_scores: list[float]


@dataclass
class ErrorCase:
    """单个检索错误分析结果。"""
    query: str
    rank: int
    pos: str
    hard_negative: str
    error_type: str
    reason: str
    pos_score: float
    neg_score: float
    margin: float
    similarity_scores: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "rank": self.rank,
            "pos": self.pos,
            "hard_negative": self.hard_negative,
            "error_type": self.error_type,
            "reason": self.reason,
            "pos_score": self.pos_score,
            "neg_score": self.neg_score,
            "margin": self.margin,
            "similarity_scores": self.similarity_scores,
            "metadata": self.metadata,
        }

    def to_example_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "rank": self.rank,
            "pos": self.pos[:200] + "..." if len(self.pos) > 200 else self.pos,
            "hard_negative": self.hard_negative[:200] + "..." if len(self.hard_negative) > 200 else self.hard_negative,
            "reason": self.reason,
            "margin": round(self.margin, 4) if math.isfinite(self.margin) else None,
        }


@dataclass
class ErrorReport:
    """错误分析报告。"""
    total_samples: int
    total_errors: int
    error_rate: float
    counts: dict[str, int]
    ratios: dict[str, float]
    examples: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    cases: list[ErrorCase] = field(default_factory=list)

    def to_dict(self, include_cases: bool = False) -> dict[str, Any]:
        payload = {
            "total_samples": self.total_samples,
            "total_errors": self.total_errors,
            "error_rate": round(self.error_rate, 4),
            "counts": self.counts,
            "ratios": {k: round(v, 4) for k, v in self.ratios.items()},
            "examples": self.examples,
        }
        if include_cases:
            payload["cases"] = [c.to_dict() for c in self.cases]
        return payload


def load_test_data(path: str | Path) -> list[TestSample]:
    """从 JSONL 文件加载测试样本。"""
    samples: list[TestSample] = []
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            query = record.get("query", "")
            pos = record.get("pos", [])
            neg = record.get("neg", [])
            if query and pos and neg:
                samples.append(TestSample(query=query, pos=pos, neg=neg))
    return samples


def load_eval_results(path: str | Path) -> list[SampleResult]:
    """从 JSON 文件加载评估结果。"""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "sample_results" in data:
            records = data["sample_results"]
        elif "samples" in data:
            records = data["samples"]
        else:
            records = [data]
    else:
        records = data

    results: list[SampleResult] = []
    for record in records:
        query = record.get("query", "")
        rank = int(record.get("rank", 0))
        scores = record.get("similarity_scores", [])
        if query and scores:
            results.append(SampleResult(query=query, rank=rank, similarity_scores=scores))
    return results


def _normalize_year(year_str: str) -> str:
    """标准化年份（两位转四位）。"""
    if len(year_str) == 2:
        yy = int(year_str)
        return str(2000 + yy if yy <= 30 else 1900 + yy)
    return year_str


def extract_years(text: str) -> set[str]:
    """提取文本中的年份。"""
    years: set[str] = set()
    for m in YEAR_RE.finditer(text):
        years.add(m.group(0))
    for m in FY_RE.finditer(text):
        years.add(_normalize_year(m.group(1)))
    for m in YEAR_RANGE_RE.finditer(text):
        years.add(m.group(1))
        years.add(m.group(2))
    return years


def extract_quarters(text: str) -> set[str]:
    """提取文本中的季度标识。"""
    quarters: set[str] = set()
    for m in QUARTER_RE.finditer(text):
        q = m.group(1)
        y = m.group(2)
        if y:
            quarters.add(f"Q{q}{_normalize_year(y)}")
        else:
            quarters.add(f"Q{q}")
    return quarters


def extract_entities(text: str) -> set[str]:
    """提取文本中的公司/主体名称。"""
    entities: set[str] = set()
    for m in CAP_ENTITY_RE.finditer(text):
        term = m.group(1).strip()
        tokens = term.lower().split()
        if all(t in STOPWORDS or t in ENTITY_SUFFIXES for t in tokens):
            continue
        if term.upper() in METRIC_ACRONYMS:
            continue
        if len(term) >= 3:
            entities.add(term)
    for m in TICKER_RE_ENTITY.finditer(text):
        token = m.group(0)
        if token not in METRIC_ACRONYMS and len(token) >= 2:
            entities.add(token)
    return entities


def _normalize_entity(entity: str) -> str:
    """规范化主体名称用于比较。"""
    tokens = re.findall(r"[A-Za-z0-9]+", entity.lower())
    return "".join(t for t in tokens if t not in ENTITY_SUFFIXES)


def extract_keywords(text: str) -> set[str]:
    """提取文本关键词（排除停用词）。"""
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    return {t for t in tokens if t not in STOPWORDS and len(t) > 2}


def _compute_overlap(set_a: set[str], set_b: set[str]) -> tuple[set[str], float]:
    """计算两个集合的重叠度。"""
    if not set_a or not set_b:
        return set(), 0.0
    inter = set_a & set_b
    ratio = len(inter) / min(len(set_a), len(set_b))
    return inter, ratio


def _has_significant_overlap(inter: set[str], ratio: float) -> bool:
    """判断是否有显著重叠。"""
    return len(inter) >= 2 or (len(inter) >= 1 and ratio >= 0.3)


def _format_set(values: set[str], max_items: int = 5) -> str:
    """格式化集合为字符串。"""
    sorted_vals = sorted(values)
    if len(sorted_vals) > max_items:
        return "{" + ", ".join(sorted_vals[:max_items]) + ", ...}"
    return "{" + ", ".join(sorted_vals) + "}"


def classify_error(
    query: str,
    pos_text: str,
    neg_text: str,
) -> tuple[str, str, dict[str, Any]]:
    """分类检索错误类型。

    Args:
        query: 查询文本
        pos_text: 正样本文本
        neg_text: 负样本文本

    Returns:
        (error_type, reason, metadata)
    """
    query_keywords = extract_keywords(query)
    pos_keywords = extract_keywords(pos_text)
    neg_keywords = extract_keywords(neg_text)

    inter_pos_neg, ratio_pos_neg = _compute_overlap(pos_keywords, neg_keywords)
    inter_q_neg, ratio_q_neg = _compute_overlap(query_keywords, neg_keywords)

    shared_topic = _has_significant_overlap(inter_pos_neg, ratio_pos_neg) or \
                   _has_significant_overlap(inter_q_neg, ratio_q_neg)
    shared_terms = inter_pos_neg | inter_q_neg

    years_query = extract_years(query)
    years_pos = extract_years(pos_text)
    years_neg = extract_years(neg_text)
    years_ref = years_query | years_pos

    quarters_query = extract_quarters(query)
    quarters_pos = extract_quarters(pos_text)
    quarters_neg = extract_quarters(neg_text)
    quarters_ref = quarters_query | quarters_pos

    entities_query = extract_entities(query)
    entities_pos = extract_entities(pos_text)
    entities_neg = extract_entities(neg_text)
    entities_ref = entities_query | entities_pos

    metadata = {
        "years_ref": sorted(years_ref),
        "years_neg": sorted(years_neg),
        "quarters_ref": sorted(quarters_ref),
        "quarters_neg": sorted(quarters_neg),
        "entities_ref": sorted(entities_ref)[:10],
        "entities_neg": sorted(entities_neg)[:10],
        "shared_terms": sorted(shared_terms)[:10],
        "overlap_ratio_pos_neg": round(ratio_pos_neg, 3),
        "overlap_ratio_query_neg": round(ratio_q_neg, 3),
    }

    if shared_topic and years_ref and years_neg and years_ref.isdisjoint(years_neg):
        reason = f"year_mismatch: ref={_format_set(years_ref)}, neg={_format_set(years_neg)}"
        return "temporal_confusion", reason, metadata

    if shared_topic and quarters_ref and quarters_neg and quarters_ref.isdisjoint(quarters_neg):
        reason = f"quarter_mismatch: ref={_format_set(quarters_ref)}, neg={_format_set(quarters_neg)}"
        return "temporal_confusion", reason, metadata

    if shared_topic and entities_ref and entities_neg:
        ref_norms = {_normalize_entity(e) for e in entities_ref if _normalize_entity(e)}
        neg_norms = {_normalize_entity(e) for e in entities_neg if _normalize_entity(e)}
        if ref_norms and neg_norms and ref_norms.isdisjoint(neg_norms):
            reason = f"entity_mismatch: ref={_format_set(entities_ref)}, neg={_format_set(entities_neg)}"
            return "entity_confusion", reason, metadata

    if _has_significant_overlap(inter_q_neg, ratio_q_neg):
        reason = f"surface_keyword_overlap: terms={_format_set(inter_q_neg)}"
    elif _has_significant_overlap(inter_pos_neg, ratio_pos_neg):
        reason = f"topic_overlap_no_dimension_mismatch: terms={_format_set(inter_pos_neg)}"
    else:
        reason = "low_overlap_fallback"

    return "semantic_confusion", reason, metadata


def select_hard_negative(
    sample: TestSample,
    result: SampleResult,
) -> tuple[str, float, float, float]:
    """选择最具竞争力的负样本。

    Returns:
        (neg_text, pos_score, neg_score, margin)
    """
    scores = result.similarity_scores
    pos_score = scores[0] if scores else float("nan")

    if len(scores) <= 1 or not sample.neg:
        neg_text = sample.neg[0] if sample.neg else ""
        return neg_text, pos_score, float("nan"), float("nan")

    max_neg_idx = 1
    max_neg_score = scores[1] if len(scores) > 1 else float("-inf")
    for i in range(2, min(len(scores), len(sample.neg) + 1)):
        if scores[i] > max_neg_score:
            max_neg_score = scores[i]
            max_neg_idx = i

    neg_text = sample.neg[max_neg_idx - 1] if max_neg_idx - 1 < len(sample.neg) else ""
    margin = max_neg_score - pos_score if math.isfinite(pos_score) else float("nan")
    return neg_text, pos_score, max_neg_score, margin


def analyze_errors(
    samples: list[TestSample],
    results: list[SampleResult],
    top_k_examples: int = 3,
) -> ErrorReport:
    """分析检索错误并生成报告。

    Args:
        samples: 测试样本列表
        results: 评估结果列表（需与 samples 顺序一致）
        top_k_examples: 每种错误类型的典型案例数量

    Returns:
        错误分析报告

    Note:
        rank 约定为 1-based，rank == 1 表示正确检索。
        samples 和 results 必须按相同顺序排列，通过索引对齐。
    """
    if len(samples) != len(results):
        print(f"Warning: samples({len(samples)}) != results({len(results)}), using min length")

    total_samples = min(len(samples), len(results))
    cases: list[ErrorCase] = []

    for i in range(total_samples):
        sample, result = samples[i], results[i]
        if result.rank == 1:
            continue

        pos_text = sample.pos[0] if sample.pos else ""
        neg_text, pos_score, neg_score, margin = select_hard_negative(sample, result)
        error_type, reason, metadata = classify_error(sample.query, pos_text, neg_text)

        cases.append(ErrorCase(
            query=sample.query,
            rank=result.rank,
            pos=pos_text,
            hard_negative=neg_text,
            error_type=error_type,
            reason=reason,
            pos_score=pos_score,
            neg_score=neg_score,
            margin=margin,
            similarity_scores=result.similarity_scores,
            metadata=metadata,
        ))

    counts: dict[str, int] = {
        "temporal_confusion": 0,
        "entity_confusion": 0,
        "semantic_confusion": 0,
    }
    for case in cases:
        counts[case.error_type] = counts.get(case.error_type, 0) + 1

    total_errors = len(cases)
    ratios = {k: v / total_errors if total_errors > 0 else 0.0 for k, v in counts.items()}

    cases_by_type: dict[str, list[ErrorCase]] = {}
    for case in cases:
        cases_by_type.setdefault(case.error_type, []).append(case)

    examples: dict[str, list[dict[str, Any]]] = {}
    for error_type, items in cases_by_type.items():
        sorted_items = sorted(
            items,
            key=lambda x: x.margin if math.isfinite(x.margin) else float("-inf"),
            reverse=True,
        )
        examples[error_type] = [c.to_example_dict() for c in sorted_items[:top_k_examples]]

    error_rate = total_errors / total_samples if total_samples > 0 else 0.0

    return ErrorReport(
        total_samples=total_samples,
        total_errors=total_errors,
        error_rate=error_rate,
        counts=counts,
        ratios=ratios,
        examples=examples,
        cases=cases,
    )


def save_report(report: ErrorReport, output_path: str | Path, include_cases: bool = False) -> None:
    """保存错误分析报告为 JSON 文件。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report.to_dict(include_cases=include_cases), f, ensure_ascii=False, indent=2)


def print_report(report: ErrorReport) -> None:
    """打印错误分析报告摘要。"""
    print(f"\n{'='*60}")
    print("检索错误分析报告")
    print(f"{'='*60}")
    print(f"总样本数: {report.total_samples}")
    print(f"错误数量: {report.total_errors}")
    print(f"错误率: {report.error_rate:.2%}")
    print(f"\n错误类型分布:")
    print(f"  - 时间混淆 (temporal_confusion): {report.counts['temporal_confusion']} ({report.ratios['temporal_confusion']:.2%})")
    print(f"  - 主体混淆 (entity_confusion): {report.counts['entity_confusion']} ({report.ratios['entity_confusion']:.2%})")
    print(f"  - 语义混淆 (semantic_confusion): {report.counts['semantic_confusion']} ({report.ratios['semantic_confusion']:.2%})")

    for error_type, examples in report.examples.items():
        if not examples:
            continue
        print(f"\n{error_type} 典型案例:")
        for i, ex in enumerate(examples, 1):
            print(f"  [{i}] Query: {ex['query'][:80]}...")
            print(f"      Reason: {ex['reason']}")
            print(f"      Margin: {ex['margin']}")
    print(f"{'='*60}\n")


def main() -> None:
    """命令行入口。"""
    import argparse

    parser = argparse.ArgumentParser(description="检索错误分析")
    parser.add_argument("--test-data", required=True, help="测试数据路径 (JSONL)")
    parser.add_argument("--eval-result", required=True, help="评估结果路径 (JSON)")
    parser.add_argument("--output", default="", help="输出报告路径 (JSON)")
    parser.add_argument("--top-k", type=int, default=3, help="每种错误类型的典型案例数量")
    parser.add_argument("--include-cases", action="store_true", help="在输出中包含所有错误案例详情")
    args = parser.parse_args()

    samples = load_test_data(args.test_data)
    results = load_eval_results(args.eval_result)
    report = analyze_errors(samples, results, top_k_examples=args.top_k)

    print_report(report)

    if args.output:
        save_report(report, args.output, include_cases=args.include_cases)
        print(f"报告已保存至: {args.output}")


if __name__ == "__main__":
    main()
