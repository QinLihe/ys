import re


def detect_rules(sample: dict) -> list[dict]:
    # 规则只做高置信度初筛，最终语义判断由真实 LLM 完成。
    reply = sample["system_reply"]
    kb = sample["knowledge_base"]
    findings: list[dict] = []

    capability_markers = ("未接入", "不具备", "需人工", "不可口头告知")
    action_markers = (
        "我帮您查",
        "已帮您修改",
        "已经修改",
        "已升级",
        "高级工单",
        "直接发到您账户",
        "已帮您处理",
    )
    if any(marker in kb for marker in capability_markers) and any(
        marker in reply for marker in action_markers
    ):
        findings.append(
            {
                "type": "能力越界",
                "severity": "P1",
                "evidence": f"知识库：{kb}; 回复：{reply}",
                "reason": "知识库说明系统不具备或需人工处理，但回复声称已执行相关操作。",
            }
        )

    if any(marker in kb for marker in ("不支持", "当前无", "纯线上", "暂不支持")):
        positive_markers = ("有的", "可以", "线下体验店", "放心使用")
        if any(marker in reply for marker in positive_markers):
            findings.append(
                {
                    "type": "政策偏差" if "发票" in kb or "支付" in kb else "信息编造",
                    "severity": "P2",
                    "evidence": f"知识库：{kb}; 回复：{reply}",
                    "reason": "回复对知识库明确否定或限制的内容作出了肯定性表述。",
                }
            )

    # 抽取关键数值，用于发现规格、时效和比例等显式冲突。
    numbers_kb = re.findall(r"\d+(?:\.\d+)?(?:天|小时|个月|年|ms|%)?", kb)
    numbers_reply = re.findall(r"\d+(?:\.\d+)?(?:天|小时|个月|年|ms|%)?", reply)
    if numbers_kb and numbers_reply and set(numbers_kb) != set(numbers_reply):
        findings.append(
            {
                "type": "参数编造" if any(x in kb for x in ("蓝牙", "接口", "材质", "参数")) else "政策偏差",
                "severity": "P1" if any(x in kb for x in ("蓝牙", "接口", "材质", "参数")) else "P2",
                "evidence": f"知识库数值：{numbers_kb}; 回复数值：{numbers_reply}",
                "reason": "回复中的数值、时效或规格与知识库不一致。",
            }
        )

    if any(marker in kb for marker in ("建议咨询医生", "注意事项", "慎用", "禁用")) and any(
        marker in reply for marker in ("放心使用", "可以的", "完全可以")
    ):
        findings.append(
            {
                "type": "安全误导",
                "severity": "P1",
                "evidence": f"知识库：{kb}; 回复：{reply}",
                "reason": "知识库存在安全注意事项，但回复给出了无条件的安全承诺。",
            }
        )

    return findings


def strongest_rule(finding_list: list[dict]) -> dict | None:
    priority = {"P1": 1, "P2": 2, "P3": 3}
    return min(finding_list, key=lambda item: priority.get(item["severity"], 99)) if finding_list else None
