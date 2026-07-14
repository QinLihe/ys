import json
from pathlib import Path
from typing import Any


REPLY_FIELDS = {"id", "user_question", "system_reply", "knowledge_base"}
GROUND_TRUTH_FIELDS = {"id", "is_hallucination", "hallucination_type", "detail"}


def _load_json(path: Path) -> Any:
    # 统一处理文件不存在和 JSON 解析错误，避免主流程重复判断。
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON 格式错误: {path}: {exc}") from exc


def load_replies(path: Path) -> list[dict]:
    data = _load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"回复数据必须是数组: {path}")
    for item in data:
        # 提前校验字段，避免错误数据进入 LLM 请求。
        if not isinstance(item, dict) or not REPLY_FIELDS.issubset(item):
            raise ValueError(f"回复数据字段不完整: {path}")
    return data


def load_ground_truth(path: Path) -> list[dict]:
    data = _load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"人工标注必须是数组: {path}")
    for item in data:
        if not isinstance(item, dict) or not GROUND_TRUTH_FIELDS.issubset(item):
            raise ValueError(f"人工标注字段不完整: {path}")
    return data
