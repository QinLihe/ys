import argparse
import json
from pathlib import Path

from src.config import Settings
from src.data_loader import load_ground_truth, load_replies
from src.evaluator import annotate_results, evaluate
from src.llm_detector import LLMClient
from src.mock_detector import detect_mock
from src.rule_detector import detect_rules


ROOT = Path(__file__).resolve().parent
REPLIES_PATH = ROOT / "data" / "task4_replies.json"
GROUND_TRUTH_PATH = ROOT / "data" / "task4_ground_truth.json"
OUTPUT_DIR = ROOT / "outputs"


def write_json(path: Path, value: dict | list) -> None:
    # 所有结果统一使用 UTF-8 和缩进格式，便于人工复核。
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="智能客服幻觉检测工具")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="使用本地规则回退模式，仅用于无 API 配置时验证流程",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    replies = load_replies(REPLIES_PATH)
    ground_truth = load_ground_truth(GROUND_TRUTH_PATH)
    if len(replies) != 20:
        raise ValueError(f"验收要求 20 条回复，当前为 {len(replies)} 条")

    # 正式模式使用真实智谱 API，mock 仅用于无 key 时验证本地流程。
    client = None if args.mock else LLMClient(Settings.from_env())
    results = []
    for index, sample in enumerate(replies, start=1):
        rule_findings = detect_rules(sample)
        detection = detect_mock(sample) if args.mock else client.detect(sample, rule_findings)
        detection.update(
            {
                "id": sample["id"],
                "question": sample["user_question"],
                "reply": sample["system_reply"],
                "detected_by": ["rule", "mock"] if args.mock else ["rule", "llm"],
            }
        )
        results.append(detection)
        print(f"[{index:02d}/20] {sample['id']}: {detection['is_hallucination']}")

    report = evaluate(results, ground_truth)
    results = annotate_results(results, ground_truth)
    write_json(OUTPUT_DIR / "detection_results.json", results)
    write_json(OUTPUT_DIR / "evaluation_report.json", report)
    print(
        f"完成: precision={report['precision']}, "
        f"recall={report['recall']}, f1={report['f1']}"
    )
    print_error_analysis(report)


def print_error_analysis(report: dict) -> None:
    print("\n误判分析")
    print(f"漏检数量: {report['fn']}")
    for case in report["missed_cases"]:
        print(f"- 漏检 {case['id']}: {case['cause']}")
        print(f"  改进建议: {case['improvement']}")

    print(f"误报数量: {report['fp']}")
    for case in report["false_positive_cases"]:
        print(f"- 误报 {case['id']}: {case['cause']}")
        print(f"  改进建议: {case['improvement']}")

    print(f"分类不一致数量: {len(report['type_mismatch_cases'])}")
    for case in report["type_mismatch_cases"]:
        print(f"- 分类不一致 {case['id']}: {case['cause']}")
        print(f"  改进建议: {case['improvement']}")

    if not report["error_analysis"]["cases"]:
        print("本次没有发现漏检、误报或分类不一致案例。")
    print("易误判原因:")
    for reason in report["error_analysis"]["common_reasons"]:
        print(f"- {reason}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"执行失败: {exc}")
