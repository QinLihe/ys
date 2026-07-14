from .rule_detector import detect_rules, strongest_rule
from .taxonomy import SEVERITY_BY_TYPE


def detect_mock(sample: dict) -> dict:
    findings = detect_rules(sample)
    strongest = strongest_rule(findings)
    if strongest:
        return {
            "is_hallucination": True,
            "hallucination_type": strongest["type"],
            "severity": strongest["severity"],
            "evidence": strongest["evidence"],
            "reason": strongest["reason"],
        }
    return {
        "is_hallucination": False,
        "hallucination_type": None,
        "severity": None,
        "evidence": "规则未发现明确冲突。",
        "reason": "Mock 模式未发现高置信度规则命中，真实 API 模式应作为正式结果。",
    }
