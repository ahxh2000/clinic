# ml_core.py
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
import matplotlib.font_manager as fm
import platform
from io import BytesIO
import base64

# 设置中文字体
def setup_chinese_font():
    """设置中文字体"""
    system = platform.system()
    if system == 'Windows':
        chinese_fonts = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'FangSong']
    elif system == 'Darwin':  # macOS
        chinese_fonts = ['PingFang SC', 'Hiragino Sans GB', 'STHeiti', 'Microsoft YaHei']
    else:  # Linux
        chinese_fonts = ['WenQuanYi Micro Hei', 'DejaVu Sans', 'Liberation Sans']

    available_fonts = [f.name for f in fm.fontManager.ttflist]

    selected_font = None
    for font in chinese_fonts:
        if font in available_fonts:
            selected_font = font
            break

    if selected_font:
        plt.rcParams['font.sans-serif'] = [selected_font]
        plt.rcParams['axes.unicode_minus'] = False
        plt.rcParams['font.size'] = 12

        # 获取字体属性
        font_path = None
        for font in fm.fontManager.ttflist:
            if font.name == selected_font:
                font_path = font.fname
                break

        if font_path:
            return fm.FontProperties(fname=font_path)

    return None

def load_and_validate_data(data_source):
    """
    加载和验证数据
    """
    try:
        # 读取数据 - 支持文件路径或DataFrame对象
        if isinstance(data_source, str):
            df = pd.read_csv(data_source)
        elif isinstance(data_source, pd.DataFrame):
            df = data_source.copy()
        else:
            raise ValueError("数据源必须是文件路径字符串或DataFrame对象")

        # 验证必需的列
        required_columns = ['PatientID', 'Outcome']
        numeric_columns = ['Glucose', 'BloodPressure', 'SkinThickness',
                          'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

        missing_required = [col for col in required_columns if col not in df.columns]
        missing_numeric = [col for col in numeric_columns if col not in df.columns]

        validation_result = {
            'success': True,
            'data': df,
            'errors': [],
            'warnings': [],
            'info': {}
        }

        # 检查必需列
        if missing_required:
            validation_result['success'] = False
            validation_result['errors'].append(f"缺少必需列: {missing_required}")

        if missing_numeric:
            validation_result['warnings'].append(f"缺少数值列: {missing_numeric}")

        # 检查数据质量
        if validation_result['success']:
            # 检查缺失值
            missing_values = df.isnull().sum()
            if missing_values.sum() > 0:
                validation_result['warnings'].append(f"发现缺失值: {missing_values[missing_values > 0].to_dict()}")

            # 基本统计信息
            X = df.drop(['PatientID', 'Outcome'], axis=1, errors='ignore')
            y = df['Outcome'] if 'Outcome' in df.columns else None

            validation_result['info'] = {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'feature_columns': len(X.columns) if len(X.columns) > 0 else 0,
                'positive_samples': int(y.sum()) if y is not None else 0,
                'negative_samples': int(len(y) - y.sum()) if y is not None else 0,
                'positive_rate': f"{(y.sum()/len(y)*100):.1f}%" if y is not None else "0%"
            }

            return validation_result, X, y, df

        return validation_result, None, None, df

    except Exception as e:
        return {
            'success': False,
            'data': None,
            'errors': [f"文件读取错误: {str(e)}"],
            'warnings': [],
            'info': {}
        }, None, None, None

def train_models(X, y, test_size=0.3, random_state=42):
    """
    训练模型
    """
    try:
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # 定义模型
        models = {
            '逻辑回归': LogisticRegression(random_state=random_state, max_iter=1000),
            '随机森林': RandomForestClassifier(n_estimators=100, random_state=random_state)
        }

        results = {}

        for name, model in models.items():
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
                'y_pred_proba': y_pred_proba,
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test
            }

        return results, X_test, y_test

    except Exception as e:
        raise Exception(f"模型训练失败: {str(e)}")

def create_visualizations(results, X_test, y_test, feature_names):
    """
    创建可视化图表，返回base64编码的图像
    """
    font_props = setup_chinese_font()

    visualizations = {}

    try:
        # 1. ROC曲线
        plt.figure(figsize=(10, 8))

        for name, result in results.items():
            fpr, tpr, _ = roc_curve(result['y_test'], result['y_pred_proba'])
            plt.plot(fpr, tpr, label=f'{name} (AUC = {result["auc"]:.3f})', linewidth=2)

        plt.plot([0, 1], [0, 1], 'k--', label='随机猜测')

        if font_props:
            plt.xlabel('假阳性率 (False Positive Rate)', fontproperties=font_props)
            plt.ylabel('真阳性率 (True Positive Rate)', fontproperties=font_props)
            plt.title('ROC曲线 - 模型性能比较', fontproperties=font_props)
            plt.legend(prop=font_props)
        else:
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve - Model Performance Comparison')
            plt.legend()

        plt.grid(True, alpha=0.3)

        # 保存为base64
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        visualizations['roc_curve'] = base64.b64encode(buffer.getvalue()).decode()
        plt.close()

        # 2. 特征重要性 (使用随机森林)
        if '随机森林' in results:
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
                plt.xlabel('Feature Importance')
                plt.title('Random Forest Feature Importance')

            plt.tight_layout()

            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
            buffer.seek(0)
            visualizations['feature_importance'] = base64.b64encode(buffer.getvalue()).decode()
            plt.close()

        # 3. 混淆矩阵 (使用最佳模型)
        best_model_name = max(results.items(), key=lambda x: x[1]['auc'])[0]
        best_result = results[best_model_name]

        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(best_result['y_test'], best_result['y_pred'])

        if font_props:
            labels = ['预测健康', '预测患病', '实际健康', '实际患病']
            ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                             xticklabels=[labels[0], labels[1]],
                             yticklabels=[labels[2], labels[3]])
            ax.set_xticklabels([labels[0], labels[1]], fontproperties=font_props)
            ax.set_yticklabels([labels[2], labels[3]], fontproperties=font_props)
            plt.title(f'混淆矩阵 - {best_model_name}\n(AUC = {best_result["auc"]:.3f})', fontproperties=font_props)
        else:
            labels = ['Predicted Healthy', 'Predicted Diabetic', 'Actual Healthy', 'Actual Diabetic']
            ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                             xticklabels=[labels[0], labels[1]],
                             yticklabels=[labels[2], labels[3]])
            plt.title(f'Confusion Matrix - {best_model_name}\n(AUC = {best_result["auc"]:.3f})')

        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        visualizations['confusion_matrix'] = base64.b64encode(buffer.getvalue()).decode()
        plt.close()

        return visualizations

    except Exception as e:
        raise Exception(f"可视化生成失败: {str(e)}")

def generate_analysis_report(results, X_test, y_test, feature_names):
    """
    生成分析报告
    """
    try:
        # 找到最佳模型
        best_model_name, best_result = max(results.items(), key=lambda x: x[1]['auc'])

        # 分类报告
        class_report = classification_report(
            best_result['y_test'], best_result['y_pred'],
            target_names=['健康', '糖尿病'],
            output_dict=True
        )

        report = {
            'summary': {
                'best_model': best_model_name,
                'auc': round(best_result['auc'], 3),
                'accuracy': round(best_result['accuracy'], 3),
                'total_samples': len(y_test),
                'positive_samples': int(y_test.sum()),
                'negative_samples': int(len(y_test) - y_test.sum())
            },
            'model_comparison': {},
            'detailed_metrics': class_report,
            'recommendations': []
        }

        # 所有模型比较
        for name, result in results.items():
            report['model_comparison'][name] = {
                'accuracy': round(result['accuracy'], 3),
                'auc': round(result['auc'], 3)
            }

        # 临床建议
        auc_score = best_result['auc']
        if auc_score > 0.9:
            performance_level = "优秀"
        elif auc_score > 0.8:
            performance_level = "良好"
        elif auc_score > 0.7:
            performance_level = "中等"
        else:
            performance_level = "较差"

        report['recommendations'] = [
            f"基于AUC = {auc_score:.3f}，该模型具有{performance_level}的判别能力",
            "可用于临床辅助筛查和风险评估",
            "建议在前瞻性研究中进一步验证模型效果"
        ]

        return report

    except Exception as e:
        raise Exception(f"报告生成失败: {str(e)}")

def save_model(model, filename):
    """
    保存训练好的模型
    """
    try:
        os.makedirs('results', exist_ok=True)
        model_path = f'results/{filename}'
        joblib.dump(model, model_path)
        return model_path
    except Exception as e:
        raise Exception(f"模型保存失败: {str(e)}")