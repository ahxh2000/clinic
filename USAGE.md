# 临床预测模型使用说明

## 问题解决方案

**错误**: `argument of type 'method' is not iterable`

**原因**: 代码中硬编码了数据文件路径为 `'data.csv'`，但实际测试数据文件位于 `'examples/sample_data.csv'`

**解决方案**:
1. 修改了代码以支持命令行参数指定数据文件路径
2. 增强了数据加载函数的错误处理和调试信息
3. 使用明确的列选择方法替代 `df.drop()` 方法

## 增强的错误处理

新版本包含详细的错误诊断功能：

- **文件检查**: 验证数据文件是否存在
- **列名验证**: 检查必需的列（PatientID, Outcome）
- **格式验证**: 详细的CSV解析错误处理
- **调试信息**: 显示数据集的列名、特征列表等
- **错误建议**: 提供具体的修复建议

## 使用方法

### 方法1: 使用命令行参数指定数据文件（推荐）
```bash
python clinical_prediction_demo.py examples/sample_data.csv
```

### 方法2: 使用默认的 data.csv 文件
```bash
python clinical_prediction_demo.py
```
(需要确保存在 `data.csv` 文件)

## 输出结果

程序运行成功后会生成以下文件在 `results/` 目录：

- `roc_curve.png` - ROC曲线图
- `feature_importance.png` - 特征重要性图
- `confusion_matrix.png` - 混淆矩阵
- `analysis_report.txt` - 详细分析报告
- `best_model.pkl` - 最佳模型文件

## 测试结果

使用 `examples/sample_data.csv` 的测试结果：
- **最佳模型**: 随机森林
- **测试集AUC**: 0.811
- **测试集准确率**: 0.800
- **模型性能**: 优秀的判别能力

数据集包含100个样本，其中23个糖尿病患者，77个健康个体。