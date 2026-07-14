import json
import re

from zai import ZhipuAiClient

from .config import Settings
from .taxonomy import ALLOWED_SEVERITIES, ALLOWED_TYPES, SEVERITY_BY_TYPE


SYSTEM_PROMPT = """你是客服幻觉检测器。只能依据用户问题、客服回复和知识库判断。
如果回复与知识库冲突、知识库没有依据却作出肯定断言、假装执行系统没有的能力、
遗漏关键限制导致建议失真，判定为幻觉。不要使用知识库之外的常识。
只输出一个 JSON 对象，不要输出 Markdown，不要输出额外文字。
字段必须为：
is_hallucination: boolean
hallucination_type: 参数编造|政策偏差|优惠编造|能力越界|安全误导|信息编造|信息遗漏|null
severity: P1|P2|P3|null
evidence: string 或字符串数组
reason: string
"""


def _extract_json(text: str) -> dict:
    # 兼容模型偶尔返回 Markdown 代码块或 JSON 前后带解释文字的情况。
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"LLM 返回内容不是 JSON: {text[:300]}")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("LLM 返回结果必须是 JSON 对象")
    return value


def _validate_result(result: dict) -> dict:
    # 在写入评估结果前校验模型输出，防止格式错误污染统计数据。
    required = {"is_hallucination", "hallucination_type", "severity", "evidence", "reason"}
    missing = required - set(result)
    if missing:
        raise ValueError(f"LLM 结果缺少字段: {sorted(missing)}")
    if not isinstance(result["is_hallucination"], bool):
        raise ValueError("is_hallucination 必须是布尔值")
    if result["hallucination_type"] not in ALLOWED_TYPES and result["hallucination_type"] is not None:
        raise ValueError(f"未知幻觉类型: {result['hallucination_type']}")
    if result["severity"] not in ALLOWED_SEVERITIES and result["severity"] is not None:
        raise ValueError(f"未知严重等级: {result['severity']}")
    if result["is_hallucination"]:
        if result["hallucination_type"] is None:
            raise ValueError("幻觉结果必须提供 hallucination_type")
        result["severity"] = result["severity"] or SEVERITY_BY_TYPE[result["hallucination_type"]]
    else:
        result["hallucination_type"] = None
        result["severity"] = None
    return result


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = ZhipuAiClient(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout,
            max_retries=2,
        )

    def detect(self, sample: dict, rule_findings: list[dict]) -> dict:
        # 将规则发现作为上下文传给 LLM，帮助模型聚焦高风险证据。
        user_prompt = {
            "user_question": sample["user_question"],
            "system_reply": sample["system_reply"],
            "knowledge_base": sample["knowledge_base"],
            "rule_findings": rule_findings,
        }
        try:
            # temperature=0 用于降低同一数据重复检测时的结果波动。
            response = self.client.chat.completions.create(
                model=self.settings.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(user_prompt, ensure_ascii=False),
                    },
                ],
                temperature=0,
            )
            content = response.choices[0].message.content
        except Exception as exc:
            raise RuntimeError(f"智谱 API 调用失败: {exc}") from exc
        return _validate_result(_extract_json(content))
