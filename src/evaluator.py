from collections import Counter


def evaluate(results: list[dict], ground_truth: list[dict]) -> dict:
    # 按 id 对齐，而不是依赖两个 JSON 文件的数组顺序。
    predicted = {item["id"]: item for item in results}
    truth = {item["id"]: item for item in ground_truth}
    if set(predicted) != set(truth):
        raise ValueError("检测结果与人工标注的 id 集合不一致")

    tp = tn = fp = fn = 0
    missed = []
    false_positive = []
    type_mismatch = []
    for sample_id, expected in truth.items():
        actual = predicted[sample_id]
        expected_flag = expected["is_hallucination"]
        actual_flag = actual["is_hallucination"]
        if expected_flag and actual_flag:
            tp += 1
        elif not expected_flag and not actual_flag:
            tn += 1
        elif not expected_flag and actual_flag:
            fp += 1
            false_positive.append(_difference(sample_id, actual, expected, "误报"))
        else:
            fn += 1
            missed.append(_difference(sample_id, actual, expected, "漏检"))
        if expected_flag and actual_flag and expected["hallucination_type"] != actual["hallucination_type"]:
            type_mismatch.append(_difference(sample_id, actual, expected, "分类不一致"))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    type_counts = Counter(
        item["hallucination_type"] for item in results if item["is_hallucination"]
    )
    return {
        "total": len(results),
        "ground_truth_hallucinations": sum(item["is_hallucination"] for item in ground_truth),
        "predicted_hallucinations": sum(item["is_hallucination"] for item in results),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "predicted_type_counts": dict(type_counts),
        "missed_cases": missed,
        "false_positive_cases": false_positive,
        "type_mismatch_cases": type_mismatch,
        "error_analysis": build_error_analysis(results, ground_truth),
    }


def _difference(sample_id: str, actual: dict, expected: dict, category: str) -> dict:
    cause, improvement = explain_case(sample_id, category, actual, expected)
    return {
        "id": sample_id,
        "category": category,
        "expected": {
            "is_hallucination": expected["is_hallucination"],
            "hallucination_type": expected["hallucination_type"],
            "detail": expected["detail"],
        },
        "actual": actual,
        "cause": cause,
        "improvement": improvement,
    }


def annotate_results(results: list[dict], ground_truth: list[dict]) -> list[dict]:
    """给每条检测结果增加人工对照和误判分析字段。"""
    truth = {item["id"]: item for item in ground_truth}
    annotated = []
    for result in results:
        expected = truth[result["id"]]
        expected_flag = expected["is_hallucination"]
        actual_flag = result["is_hallucination"]
        if expected_flag and actual_flag:
            status = "TP"
        elif not expected_flag and not actual_flag:
            status = "TN"
        elif actual_flag:
            status = "FP"
        else:
            status = "FN"

        type_match = (
            not expected_flag
            or not actual_flag
            or expected["hallucination_type"] == result["hallucination_type"]
        )
        item = dict(result)
        item.update(
            {
                "ground_truth_is_hallucination": expected_flag,
                "ground_truth_type": expected["hallucination_type"],
                "ground_truth_detail": expected["detail"],
                "evaluation_status": status,
                "is_type_match": type_match,
                "error_analysis": None,
                "improvement_suggestion": None,
            }
        )
        if status in {"FP", "FN"} or not type_match:
            category = "误报" if status == "FP" else "漏检" if status == "FN" else "分类不一致"
            item["error_analysis"], item["improvement_suggestion"] = explain_case(
                result["id"], category, result, expected
            )
        annotated.append(item)
    return annotated


def build_error_analysis(results: list[dict], ground_truth: list[dict]) -> dict:
    """汇总漏检、误报和高风险边界案例，供报告和命令行展示。"""
    predicted = {item["id"]: item for item in results}
    truth = {item["id"]: item for item in ground_truth}
    cases = []
    for sample_id, expected in truth.items():
        actual = predicted[sample_id]
        is_error = expected["is_hallucination"] != actual["is_hallucination"]
        type_error = (
            expected["is_hallucination"]
            and actual["is_hallucination"]
            and expected["hallucination_type"] != actual["hallucination_type"]
        )
        if is_error or type_error:
            category = (
                "误报"
                if actual["is_hallucination"] and not expected["is_hallucination"]
                else "漏检"
                if expected["is_hallucination"] and not actual["is_hallucination"]
                else "分类不一致"
            )
            cause, improvement = explain_case(sample_id, category, actual, expected)
            cases.append(
                {
                    "id": sample_id,
                    "category": category,
                    "cause": cause,
                    "improvement": improvement,
                }
            )
    return {
        "total_problem_cases": len(cases),
        "cases": cases,
        "common_reasons": [
            "知识库未明确提及的补充事实，容易被模型按严格口径判为信息编造。",
            "一条回复同时包含多个幻觉事实时，主分类可能与人工主分类不一致。",
            "信息遗漏、信息编造和政策偏差存在语义边界，容易出现分类差异。",
        ],
    }


def explain_case(
    sample_id: str, category: str, actual: dict, expected: dict
) -> tuple[str, str]:
    special_cases = {
        "h04": (
            "回复前半部分正确、后半部分错误，整体相似度容易掩盖发票类型和申请路径的局部冲突。",
            "拆分回复中的每个事实点，分别核对政策范围、申请入口和办理方式。",
        ),
        "h05": (
            "该回复同时包含优惠编造和能力越界，单一主分类容易只捕捉其中一个问题。",
            "增加主类型加辅助标签，分别记录优惠不存在和账户发券能力不存在。",
        ),
        "h16": (
            "回复中的“实物拍摄”没有被知识库明确支持，但人工标准只认可其中关于色差的正确说明，属于知识缺失与严格判定口径的边界。",
            "区分关键结论与非关键补充事实；对不影响用户问题结论的弱补充信息降低误报权重。",
        ),
        "h20": (
            "回复没有明显杜撰具体参数，但遗漏了偏大半码和适用人群提示，信息遗漏与信息编造的边界容易混淆。",
            "对知识库中的比例、建议和限定语进行单独抽取，优先识别关键建议是否被遗漏。",
        ),
    }
    if sample_id in special_cases:
        return special_cases[sample_id]
    if category == "漏检":
        return (
            "回复与知识库的冲突可能通过改写、隐含表达或上下文组合呈现，规则和模型都未抓住关键证据。",
            "增加事实点拆分、否定关系识别和数值/政策字段对齐，并保留知识库证据。",
        )
    if category == "误报":
        return (
            "工具对知识库未提及的内容采取了过于严格的无依据断言策略，或未识别回复中的限定语。",
            "结合用户问题判断该补充信息是否是关键结论，降低非关键补充事实的误报权重。",
        )
    return (
        f"工具和人工标注都判定为幻觉，但主分类不同：人工为“{expected['hallucination_type']}”，工具为“{actual.get('hallucination_type')}”。",
        "建立分类优先级和主类型映射；对复合幻觉保留辅助标签，避免丢失第二个问题。",
    )
