# clinical_prediction_demo.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, roc_auc_score, roc_curve)
import joblib
import os

# 设置中文字体和美观的绘图风格
import matplotlib.font_manager as fm
import platform

# 根据操作系统选择合适的中文字体
system = platform.system()
if system == 'Windows':
    chinese_fonts = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'FangSong']
elif system == 'Darwin':  # macOS
    chinese_fonts = ['PingFang SC', 'Hiragino Sans GB', 'STHeiti', 'Microsoft YaHei']
else:  # Linux
    chinese_fonts = ['WenQuanYi Micro Hei', 'DejaVu Sans', 'Liberation Sans']

available_fonts = [f.name for f in fm.fontManager.ttflist]

# 找到第一个可用的中文字体
selected_font = None
for font in chinese_fonts:
    if font in available_fonts:
        selected_font = font
        break

if selected_font:
    # 强制设置中文字体
    plt.rcParams['font.sans-serif'] = [selected_font]
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 12

    # 清除matplotlib字体缓存
    try:
        import matplotlib as mpl
        mpl.font_manager._rebuild()
    except:
        pass

    print(f"使用中文字体: {selected_font}")

    # 获取字体文件路径
    font_path = None
    for font in fm.fontManager.ttflist:
        if font.name == selected_font:
            font_path = font.fname
            break

    if font_path:
        print(f"字体文件路径: {font_path}")

        # 测试中文字体是否可用
        try:
            fig, ax = plt.subplots(figsize=(1, 1))
            prop = fm.FontProperties(fname=font_path)
            ax.text(0.5, 0.5, '测试中文', fontproperties=prop)
            plt.close(fig)
            print("中文字体测试成功")
        except Exception as e:
            print(f"中文字体测试失败: {e}")
    else:
        print("警告: 无法找到字体文件路径")
else:
    # 如果没有中文字体，使用默认字体并给出警告
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    print("警告: 未找到中文字体，将使用默认字体，中文显示可能不正常")

sns.set_style("whitegrid")

def load_and_preprocess_data(file_path):
    """
    加载和预处理数据
    """
    print("步骤1: 正在加载数据...")

    try:
        # 检查文件是否存在
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"数据文件不存在: {file_path}")

        # 加载数据
        df = pd.read_csv(file_path)
        print(f"   数据加载成功! 共 {df.shape[0]} 行, {df.shape[1]} 列")

        # 显示列名
        print(f"   列名: {list(df.columns)}")

        # 检查必需的列是否存在
        required_columns = ['PatientID', 'Outcome']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"缺少必需的列: {missing_columns}")

        # 检查缺失值
        print("\n检查缺失值:")
        print(df.isnull().sum())

        # 分离特征和目标变量
        feature_columns = [col for col in df.columns if col not in ['PatientID', 'Outcome']]
        X = df[feature_columns]  # 使用明确的列选择而不是drop
        y = df['Outcome']

        print(f"\n数据概览:")
        print(f"   特征数量: {X.shape[1]}")
        print(f"   样本数量: {X.shape[0]}")
        print(f"   特征列: {list(X.columns)}")
        print(f"   患病样本: {y.sum()} ({(y.sum()/len(y))*100:.1f}%)")
        print(f"   健康样本: {len(y)-y.sum()} ({((len(y)-y.sum())/len(y))*100:.1f}%)")

        return X, y, df

    except FileNotFoundError as e:
        print(f"[ERROR] 文件读取错误: {e}")
        raise
    except pd.errors.EmptyDataError:
        print("[ERROR] 文件读取错误: CSV文件为空")
        raise
    except pd.errors.ParserError as e:
        print(f"[ERROR] 文件读取错误: CSV格式解析失败 - {e}")
        raise
    except Exception as e:
        print(f"[ERROR] 数据处理失败:")
        print(f"- 错误类型: {type(e).__name__}")
        print(f"- 错误信息: {e}")
        print(f"- 文件路径: {file_path}")
        print(f"- 建议检查: 1) 文件是否存在 2) 文件格式是否正确 3) 是否有正确的列名")
        raise

def train_models(X, y):
    """
    训练多个模型并比较性能
    """
    print("\n步骤2: 开始训练模型...")

    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"   训练集: {X_train.shape[0]} 个样本")
    print(f"   测试集: {X_test.shape[0]} 个样本")

    # 定义模型
    models = {
        '逻辑回归': LogisticRegression(random_state=42, max_iter=1000),
        '随机森林': RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = {}

    for name, model in models.items():
        print(f"   正在训练 {name}...")

        # 训练模型
        model.fit(X_train, y_train)

        # 预测
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # 计算指标
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)

        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'auc': auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

        print(f"      准确率: {accuracy:.3f}, AUC: {auc:.3f}")

    return results, X_test, y_test, models

def create_visualizations(results, X_test, y_test, feature_names, df):
    """
    创建可视化图表
    """
    print("\n步骤3: 生成可视化图表...")

    # 创建输出文件夹
    os.makedirs('results', exist_ok=True)

    # 获取字体属性
    font_props = None
    if 'selected_font' in globals() and selected_font:
        # 尝试找到字体文件路径
        for font in fm.fontManager.ttflist:
            if font.name == selected_font:
                font_props = fm.FontProperties(fname=font.fname)
                break

    # 1. ROC曲线
    plt.figure(figsize=(10, 8))

    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
        plt.plot(fpr, tpr, label=f'{name} (AUC = {result["auc"]:.3f})', linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='随机猜测')

    # 使用指定的字体属性
    if font_props:
        plt.xlabel('假阳性率 (False Positive Rate)', fontproperties=font_props)
        plt.ylabel('真阳性率 (True Positive Rate)', fontproperties=font_props)
        plt.title('ROC曲线 - 模型性能比较', fontproperties=font_props)
        plt.legend(prop=font_props)
    else:
        plt.xlabel('假阳性率 (False Positive Rate)')
        plt.ylabel('真阳性率 (True Positive Rate)')
        plt.title('ROC曲线 - 模型性能比较')
        plt.legend()

    plt.grid(True, alpha=0.3)
    plt.savefig('results/roc_curve.png', dpi=300, bbox_inches='tight')
    print("   ROC曲线已保存: results/roc_curve.png")

    # 2. 特征重要性 (使用随机森林)
    rf_model = results['随机森林']['model']
    feature_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=True)

    plt.figure(figsize=(10, 6))
    plt.barh(feature_imp['feature'], feature_imp['importance'])

    if font_props:
        plt.xlabel('特征重要性', fontproperties=font_props)
        plt.title('随机森林特征重要性排序', fontproperties=font_props)
    else:
        plt.xlabel('特征重要性')
        plt.title('随机森林特征重要性排序')

    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=300, bbox_inches='tight')
    print("   特征重要性图已保存: results/feature_importance.png")

    # 3. 混淆矩阵 (使用随机森林)
    best_model_name = max(results.items(), key=lambda x: x[1]['auc'])[0]
    best_result = results[best_model_name]

    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, best_result['y_pred'])

    # 创建自定义标签，支持中文字体
    labels = ['预测健康', '预测患病', '实际健康', '实际患病']

    # 使用seaborn创建热力图
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                     xticklabels=[labels[0], labels[1]],
                     yticklabels=[labels[2], labels[3]])

    # 如果有中文字体，设置坐标轴标签的字体
    if font_props:
        # 设置刻度标签的字体
        ax.set_xticklabels([labels[0], labels[1]], fontproperties=font_props)
        ax.set_yticklabels([labels[2], labels[3]], fontproperties=font_props)
        plt.title(f'混淆矩阵 - {best_model_name}\n(最佳模型, AUC = {best_result["auc"]:.3f})', fontproperties=font_props)
    else:
        plt.title(f'混淆矩阵 - {best_model_name}\n(最佳模型, AUC = {best_result["auc"]:.3f})')

    plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("   混淆矩阵已保存: results/confusion_matrix.png")

    plt.close('all')

def generate_report(results, X_test, y_test, feature_names):
    """
    生成文本报告
    """
    print("\n步骤4: 生成分析报告...")

    # 找到最佳模型
    best_model_name, best_result = max(results.items(), key=lambda x: x[1]['auc'])

    report = f"""
临床预测模型分析报告
================================

模型性能总结
----------------
最佳模型: {best_model_name}
测试集AUC: {best_result['auc']:.3f}
测试集准确率: {best_result['accuracy']:.3f}

所有模型比较
"""

    for name, result in results.items():
        report += f"- {name}: 准确率 = {result['accuracy']:.3f}, AUC = {result['auc']:.3f}\n"

    report += f"""
最佳模型详细评估
{classification_report(y_test, best_result['y_pred'],
                      target_names=['健康', '糖尿病'])}

临床建议
------------
1. 基于AUC = {best_result['auc']:.3f}，该模型具有{'优秀' if best_result['auc'] > 0.8 else '良好'}的判别能力
2. 可用于临床辅助筛查和风险评估
3. 建议在前瞻性研究中进一步验证模型效果

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
    """

    # 保存报告
    with open('results/analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    print("   分析报告已保存: results/analysis_report.txt")
    print("\n" + "="*50)
    print(report)
    print("="*50)

def main(data_file='data.csv'):
    """
    主函数
    """
    print("="*60)
    print("临床预测模型自动化分析系统")
    print("="*60)

    print(f"正在使用数据文件: {data_file}")

    try:
        # 1. 加载数据
        X, y, df = load_and_preprocess_data(data_file)
        feature_names = X.columns.tolist()

        # 2. 训练模型
        results, X_test, y_test, models = train_models(X, y)

        # 3. 创建可视化
        create_visualizations(results, X_test, y_test, feature_names, df)

        # 4. 生成报告
        generate_report(results, X_test, y_test, feature_names)

        # 5. 保存最佳模型
        best_model_name = max(results.items(), key=lambda x: x[1]['auc'])[0]
        best_model = results[best_model_name]['model']
        joblib.dump(best_model, 'results/best_model.pkl')
        print(f"\n最佳模型已保存: results/best_model.pkl")

        print(f"\n分析完成！请查看 'results' 文件夹中的结果文件。")

    except Exception as e:
        print(f"\n出错: {e}")
        print("请检查数据文件是否存在且格式正确。")

if __name__ == "__main__":
    import sys

    # 如果提供了命令行参数，使用它作为数据文件路径
    if len(sys.argv) > 1:
        data_file = sys.argv[1]
    else:
        data_file = 'data.csv'

    main(data_file)