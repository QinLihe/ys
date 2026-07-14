# 智能客服幻觉检测工具

## 项目文件

- `main.py`：程序入口，负责读取数据、逐条检测、生成结果和评估报告。
- `visualize_results.py`：读取检测结果并生成混淆矩阵、指标、类型分布和逐样本状态图表。
- `src/config.py`：智谱 API 配置，包含 API 地址、模型和演示用 key 的读取逻辑。
- `src/data_loader.py`：读取并校验回复数据和人工标注数据。
- `src/taxonomy.py`：定义幻觉分类和严重等级。
- `src/rule_detector.py`：执行高置信度规则初筛，例如能力越界和数值冲突。
- `src/llm_detector.py`：调用智谱 `ZhipuAiClient`，完成语义复核和结构化结果校验。
- `src/mock_detector.py`：无 API 配置时用于本地流程验证的规则回退模式。
- `src/evaluator.py`：计算 TP、TN、FP、FN、Precision、Recall 和 F1。
- `requirements.txt`：项目 Python 依赖。
- `data/task4_replies.json`：20 条客服回复测试数据。
- `data/task4_ground_truth.json`：人工标注标准答案。
- `outputs/`：程序运行后生成检测结果和评估报告的目录。
- `需求分析文档.md`：业务需求、分类体系和验收口径。
- `实现方案.md`：技术架构、模块设计和可执行验收标准。

## 项目目标

基于用户问题、客服回复和知识库，使用规则检测与真实 LLM API 复核的方式，识别客服回复中的幻觉，并与人工标注结果对比。

## 分类体系

- 参数编造
- 政策偏差
- 优惠编造
- 能力越界
- 安全误导
- 信息编造
- 信息遗漏

严重等级：

- `P1`：安全、能力执行、关键参数等严重问题
- `P2`：政策、权益、优惠和事实信息错误
- `P3`：遗漏限定条件或建议不够准确

## 检测方法
 1. 规则引擎初筛                                                                                                                                                                   
      - 检测能力越界                                                                                                                                                                
      - 检测明确的“不支持/未接入”与肯定回复冲突                                                                                                                                     
      - 检测数值、时效、规格不一致                                                                                                                                                  
      - 检测安全注意事项与“放心使用”等表述冲突                                                                                                                                      
                                                                                                                                                                                    
  2. LLM 语义复核                                                                                                                                                                   
      - 将用户问题、客服回复、知识库和规则初筛结果一起发送给智谱 LLM                                                                                                                
      - LLM 判断是否幻觉                                                                                                                                                            
      - 输出类型、严重等级、证据和原因
      - 对规则未覆盖的语义问题进行补充判断
  3. 流程为： 客服样本 -> 规则初筛-> 智谱 LLM 复核-> 结果校验-> 与 ground_truth 对比-> 输出误检分析

## 检出率数据
    准确率：0.9474
    召回率：1.0
    f1分数：0.973

## AI 工具使用情况。
使用codex辅助开发，模型是gpt5.4


## 环境配置

本项目使用智谱官方 Python SDK `zai-sdk` 调用国内平台 API。先安装依赖：

```powershell
pip install -r requirements.txt
```

设置以下环境变量：

```powershell
$env:ZAI_BASE_URL="https://open.bigmodel.cn/api/paas/v4/"
$env:ZAI_API_KEY="your_api_key"
$env:ZAI_MODEL="glm-5.2"
$env:LLM_TIMEOUT="60"
```

`ZAI_BASE_URL` 和 `ZAI_MODEL` 已有默认值，通常只需要配置 `ZAI_API_KEY`。API 地址和 key 不写入源代码或提交文件。

仅用于本次演示时，也可以直接编辑 `src/config.py` 文件顶部的
`DEMO_ZAI_API_KEY`。环境变量配置优先级更高。

## 运行

正式检测使用真实 API：

```powershell
python main.py
```

无 API 配置时仅可用本地回退模式验证流程：

```powershell
python main.py --mock
```

生成检测结果图表：

```powershell
python visualize_results.py
```

图表会弹出显示，并保存为 `outputs/detection_visualization.png`。

## 输入与输出

输入：

- `data/task4_replies.json`
- `data/task4_ground_truth.json`

输出：

- `outputs/detection_results.json`
- `outputs/evaluation_report.json`
- `outputs/detection_visualization.png`

`detection_results.json` 中的评估字段：

- `ground_truth_is_hallucination`：人工标注是否为幻觉
- `ground_truth_type`：人工标注的幻觉类型
- `ground_truth_detail`：人工标注说明
- `evaluation_status`：`TP`、`TN`、`FP` 或 `FN`
- `is_type_match`：工具分类是否与人工分类一致
- `error_analysis`：漏检、误报或分类不一致的原因
- `improvement_suggestion`：对应改进建议

## 评估指标

- `TP`：人工和工具都判定为幻觉
- `TN`：人工和工具都判定为非幻觉
- `FP`：工具误报
- `FN`：工具漏检
- `Precision`
- `Recall`
- `F1`



## 运行截图
![img_1.png](img/img_1.png)
![img.png](img/img.png)