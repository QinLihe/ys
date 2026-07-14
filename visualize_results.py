import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "outputs" / "detection_results.json"
GROUND_TRUTH_PATH = ROOT / "data" / "task4_ground_truth.json"
REPORT_PATH = ROOT / "outputs" / "evaluation_report.json"
OUTPUT_PATH = ROOT / "outputs" / "detection_visualization.png"


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"找不到文件，请先运行 python main.py: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def configure_fonts() -> None:
    # 优先使用 Windows 常见中文字体，避免图表标题出现乱码。
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def draw_confusion_matrix(ax, results: list[dict], ground_truth: list[dict]) -> None:
    predicted = {item["id"]: item["is_hallucination"] for item in results}
    truth = {item["id"]: item["is_hallucination"] for item in ground_truth}
    matrix = [
        [
            sum(not truth[item_id] and not predicted[item_id] for item_id in truth),
            sum(not truth[item_id] and predicted[item_id] for item_id in truth),
        ],
        [
            sum(truth[item_id] and not predicted[item_id] for item_id in truth),
            sum(truth[item_id] and predicted[item_id] for item_id in truth),
        ],
    ]

    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title("混淆矩阵")
    ax.set_xlabel("工具预测")
    ax.set_ylabel("人工标注")
    ax.set_xticks([0, 1], ["非幻觉", "幻觉"])
    ax.set_yticks([0, 1], ["非幻觉", "幻觉"])
    for row in range(2):
        for col in range(2):
            ax.text(col, row, matrix[row][col], ha="center", va="center", fontsize=16)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def draw_metrics(ax, report: dict) -> None:
    names = ["Precision", "Recall", "F1"]
    values = [report["precision"], report["recall"], report["f1"]]
    bars = ax.bar(names, values, color=["#2f6690", "#3d8b5f", "#d98e04"])
    ax.set_ylim(0, 1)
    ax.set_title("检测指标")
    ax.set_ylabel("分数")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value / 2,
            f"{value:.4f}",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )


def draw_type_distribution(ax, results: list[dict]) -> None:
    counts = Counter(
        item["hallucination_type"]
        for item in results
        if item["is_hallucination"] and item["hallucination_type"]
    )
    labels = list(counts) or ["无"]
    values = [counts[label] for label in labels] or [0]
    bars = ax.bar(labels, values, color="#5b8ff9")
    ax.set_title("检测出的幻觉类型")
    ax.set_ylabel("数量")
    ax.tick_params(axis="x", rotation=30)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.1, value, ha="center")


def draw_sample_status(ax, results: list[dict], ground_truth: list[dict]) -> None:
    truth = {item["id"]: item["is_hallucination"] for item in ground_truth}
    labels = [item["id"] for item in results]
    statuses = []
    colors = []
    for item in results:
        expected = truth[item["id"]]
        actual = item["is_hallucination"]
        if expected and actual:
            statuses.append("TP")
            colors.append("#3d8b5f")
        elif not expected and not actual:
            statuses.append("TN")
            colors.append("#2f6690")
        elif actual:
            statuses.append("FP")
            colors.append("#d1495b")
        else:
            statuses.append("FN")
            colors.append("#f0a202")

    positions = range(len(labels))
    ax.bar(positions, [1] * len(labels), color=colors)
    ax.set_title("逐样本检测结果")
    ax.set_ylabel("结果")
    ax.set_xticks(list(positions), labels, rotation=45)
    ax.set_yticks([])
    for position, status in zip(positions, statuses):
        ax.text(position, 0.5, status, ha="center", va="center", color="white", fontweight="bold")


def main() -> None:
    configure_fonts()
    results = load_json(RESULTS_PATH)
    ground_truth = load_json(GROUND_TRUTH_PATH)
    report = load_json(REPORT_PATH)

    figure, axes = plt.subplots(2, 2, figsize=(16, 11))
    figure.suptitle("智能客服幻觉检测结果可视化", fontsize=18, fontweight="bold")
    draw_confusion_matrix(axes[0, 0], results, ground_truth)
    draw_metrics(axes[0, 1], report)
    draw_type_distribution(axes[1, 0], results)
    draw_sample_status(axes[1, 1], results, ground_truth)
    figure.tight_layout(rect=(0, 0, 1, 0.96))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    print(f"可视化图表已保存: {OUTPUT_PATH}")
    plt.show()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"可视化失败: {exc}")
