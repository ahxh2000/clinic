# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import base64
import io
import time
from datetime import datetime
import os

# 导入自定义模块
from ml_core import load_and_validate_data, train_models, create_visualizations, generate_analysis_report, save_model
from data_validator import validate_csv_format, generate_sample_data, get_data_format_description, clean_data

# 页面配置
st.set_page_config(
    page_title="临床预测模型Web系统",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .error-message {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # 主标题
    st.markdown('<h1 class="main-header">🏥 临床预测模型Web系统</h1>', unsafe_allow_html=True)

    # 侧边栏导航
    st.sidebar.title("功能导航")
    page = st.sidebar.selectbox(
        "选择功能",
        ["📊 数据上传", "🤖 模型配置", "📈 结果分析", "📋 使用说明"]
    )

    # 初始化session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'X' not in st.session_state:
        st.session_state.X = None
    if 'y' not in st.session_state:
        st.session_state.y = None
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'model_results' not in st.session_state:
        st.session_state.model_results = None
    if 'analysis_report' not in st.session_state:
        st.session_state.analysis_report = None

    # 页面路由
    if page == "📊 数据上传":
        data_upload_page()
    elif page == "🤖 模型配置":
        model_config_page()
    elif page == "📈 结果分析":
        results_analysis_page()
    elif page == "📋 使用说明":
        instructions_page()

def data_upload_page():
    st.header("📊 数据上传与验证")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("上传CSV文件")
        uploaded_file = st.file_uploader(
            "选择CSV文件",
            type=['csv'],
            help="请上传包含患者临床数据的CSV文件"
        )

        if uploaded_file is not None:
            try:
                # 读取数据
                df = pd.read_csv(uploaded_file)

                # 验证数据格式
                validation_result = validate_csv_format(df)

                if validation_result['is_valid']:
                    st.success("✅ 数据格式验证通过！")

                    # 存储数据到session state
                    st.session_state.df = df

                    # 显示数据信息
                    with st.expander("📋 数据详细信息", expanded=True):
                        col_info1, col_info2, col_info3 = st.columns(3)

                        with col_info1:
                            st.metric("总行数", validation_result['info']['total_rows'])
                        with col_info2:
                            st.metric("总列数", validation_result['info']['total_columns'])
                        with col_info3:
                            st.metric("特征列数", validation_result['info']['feature_columns'])

                    # 显示警告
                    if validation_result['warnings']:
                        st.warning("⚠️ 数据质量警告:")
                        for warning in validation_result['warnings']:
                            st.write(f"• {warning}")

                    # 数据预览
                    st.subheader("📊 数据预览")
                    st.dataframe(df.head(10), use_container_width=True)

                    # 数据清洗选项
                    if st.checkbox("🧹 自动清洗数据（移除重复值、处理缺失值）"):
                        cleaned_df, cleaning_info = clean_data(df)
                        st.success(f"数据清洗完成！移除了{cleaning_info['removed_duplicates']}行重复数据")
                        st.session_state.df = cleaned_df
                        st.dataframe(cleaned_df.head(10), use_container_width=True)

                    # 加载和验证数据
                    with st.spinner("正在处理数据..."):
                        validation_result_loaded, X, y, df_processed = load_and_validate_data(st.session_state.df)

                        if validation_result_loaded['success']:
                            st.session_state.X = X
                            st.session_state.y = y
                            st.success("🎉 数据加载成功！可以进入模型配置页面了。")

                            # 显示数据统计
                            col_stat1, col_stat2, col_stat3 = st.columns(3)
                            with col_stat1:
                                st.metric("患病样本", validation_result_loaded['info']['positive_samples'])
                            with col_stat2:
                                st.metric("健康样本", validation_result_loaded['info']['negative_samples'])
                            with col_stat3:
                                st.metric("患病率", validation_result_loaded['info']['positive_rate'])
                        else:
                            st.error("❌ 数据处理失败:")
                            for error in validation_result_loaded['errors']:
                                st.write(f"• {error}")

                else:
                    st.error("❌ 数据格式验证失败:")
                    for error in validation_result['errors']:
                        st.write(f"• {error}")

            except Exception as e:
                st.error(f"❌ 文件读取错误: {str(e)}")

    with col2:
        st.subheader("📄 数据格式说明")
        with st.expander("查看格式要求", expanded=True):
            st.markdown(get_data_format_description())

        st.subheader("📥 下载示例数据")
        if st.button("生成并下载示例数据"):
            sample_data = generate_sample_data()
            csv = sample_data.to_csv(index=False)
            st.download_button(
                label="下载示例CSV文件",
                data=csv,
                file_name="sample_clinical_data.csv",
                mime="text/csv"
            )

            st.dataframe(sample_data.head(), use_container_width=True)

def model_config_page():
    st.header("🤖 模型配置与训练")

    # 检查数据是否已加载
    if st.session_state.X is None or st.session_state.y is None:
        st.warning("⚠️ 请先在数据上传页面加载数据！")
        return

    # 模型配置
    st.subheader("🎛️ 模型参数配置")

    col1, col2 = st.columns(2)

    with col1:
        test_size = st.slider("测试集比例", 0.1, 0.5, 0.3, 0.05)
        random_state = st.number_input("随机种子", value=42, min_value=1, max_value=1000)

    with col2:
        model_options = st.multiselect(
            "选择要训练的模型",
            ["逻辑回归", "随机森林"],
            default=["逻辑回归", "随机森林"]
        )

    # 显示数据信息
    st.subheader("📊 当前数据信息")
    col_info1, col_info2, col_info3 = st.columns(3)

    with col_info1:
        st.metric("样本总数", len(st.session_state.X))
    with col_info2:
        st.metric("特征数量", st.session_state.X.shape[1])
    with col_info3:
        st.metric("训练样本", int(len(st.session_state.X) * (1 - test_size)))

    # 训练按钮
    if st.button("🚀 开始训练模型", type="primary", disabled=len(model_options) == 0):
        if len(model_options) == 0:
            st.error("请至少选择一个模型！")
            return

        # 创建进度条
        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            # 过滤模型选项
            if len(model_options) < 2:
                # 如果只选择了一个模型，需要修改训练函数
                status_text.text("正在训练模型...")
                progress_bar.progress(20)

                # 临时修改训练函数以支持选择的模型
                results, X_test, y_test = train_models(
                    st.session_state.X,
                    st.session_state.y,
                    test_size=test_size,
                    random_state=random_state
                )

                # 只保留选择的模型结果
                results = {name: result for name, result in results.items() if name in model_options}

                progress_bar.progress(80)
                status_text.text("生成分析报告...")

            else:
                status_text.text("正在训练模型...")
                progress_bar.progress(20)

                results, X_test, y_test = train_models(
                    st.session_state.X,
                    st.session_state.y,
                    test_size=test_size,
                    random_state=random_state
                )
                progress_bar.progress(80)
                status_text.text("生成分析报告...")

            # 生成分析报告
            analysis_report = generate_analysis_report(results, X_test, y_test, st.session_state.X.columns.tolist())

            progress_bar.progress(100)
            status_text.text("训练完成！")

            # 存储结果
            st.session_state.model_results = results
            st.session_state.analysis_report = analysis_report

            # 显示训练结果摘要
            st.success("🎉 模型训练完成！")

            st.subheader("📈 训练结果摘要")

            # 模型性能比较
            comparison_data = []
            for name, result in results.items():
                comparison_data.append({
                    '模型': name,
                    '准确率': result['accuracy'],
                    'AUC': result['auc']
                })

            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True)

            # 最佳模型信息
            best_model = max(results.items(), key=lambda x: x[1]['auc'])
            st.info(f"🏆 最佳模型: {best_model[0]} (AUC: {best_model[1]['auc']:.3f})")

            # 跳转到结果页面
            if st.button("📊 查看详细结果", type="secondary"):
                st.rerun()

        except Exception as e:
            st.error(f"❌ 训练失败: {str(e)}")
            progress_bar.empty()
            status_text.empty()

def results_analysis_page():
    st.header("📈 结果分析")

    # 检查是否有结果
    if st.session_state.model_results is None:
        st.warning("⚠️ 请先训练模型！")
        return

    results = st.session_state.model_results
    analysis_report = st.session_state.analysis_report

    # 创建标签页
    tab1, tab2, tab3, tab4 = st.tabs(["📊 性能概览", "📈 可视化图表", "📋 详细报告", "💾 下载结果"])

    with tab1:
        st.subheader("🏆 模型性能概览")

        # 性能指标卡片
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("最佳模型", analysis_report['summary']['best_model'])
        with col2:
            st.metric("AUC得分", f"{analysis_report['summary']['auc']:.3f}")
        with col3:
            st.metric("准确率", f"{analysis_report['summary']['accuracy']:.3f}")
        with col4:
            st.metric("测试样本数", analysis_report['summary']['total_samples'])

        # 模型比较表
        st.subheader("📊 模型比较")
        comparison_data = []
        for name, metrics in analysis_report['model_comparison'].items():
            comparison_data.append({
                '模型': name,
                '准确率': metrics['accuracy'],
                'AUC': metrics['auc']
            })

        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)

        # 详细指标
        st.subheader("📋 详细性能指标")

        best_model_name = analysis_report['summary']['best_model']
        best_result = results[best_model_name]

        # 创建分类报告表格
        class_report = analysis_report['detailed_metrics']

        # 精确率、召回率、F1分数表格
        metrics_data = []
        for class_name in ['健康', '糖尿病']:
            if class_name in class_report:
                metrics_data.append({
                    '类别': class_name,
                    '精确率': f"{class_report[class_name]['precision']:.3f}",
                    '召回率': f"{class_report[class_name]['recall']:.3f}",
                    'F1分数': f"{class_report[class_name]['f1-score']:.3f}",
                    '支持度': int(class_report[class_name]['support'])
                })

        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)

        # 临床建议
        st.subheader("💡 临床建议")
        for i, recommendation in enumerate(analysis_report['recommendations'], 1):
            st.write(f"{i}. {recommendation}")

    with tab2:
        st.subheader("📈 可视化图表")

        try:
            # 生成可视化
            visualizations = create_visualizations(
                results,
                results[list(results.keys())[0]]['X_test'],
                results[list(results.keys())[0]]['y_test'],
                st.session_state.X.columns.tolist()
            )

            # 显示图表
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                if 'roc_curve' in visualizations:
                    st.image(f"data:image/png;base64,{visualizations['roc_curve']}",
                            caption="ROC曲线", use_container_width=True)

                if 'confusion_matrix' in visualizations:
                    st.image(f"data:image/png;base64,{visualizations['confusion_matrix']}",
                            caption="混淆矩阵", use_container_width=True)

            with chart_col2:
                if 'feature_importance' in visualizations:
                    st.image(f"data:image/png;base64,{visualizations['feature_importance']}",
                            caption="特征重要性", use_container_width=True)

        except Exception as e:
            st.error(f"图表生成失败: {str(e)}")

    with tab3:
        st.subheader("📋 详细分析报告")

        # 生成文本报告
        report_text = f"""
        ## 临床预测模型分析报告
        ### 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

        ### 模型性能总结
        - **最佳模型**: {analysis_report['summary']['best_model']}
        - **AUC得分**: {analysis_report['summary']['auc']:.3f}
        - **准确率**: {analysis_report['summary']['accuracy']:.3f}
        - **测试样本数**: {analysis_report['summary']['total_samples']}
        - **阳性样本**: {analysis_report['summary']['positive_samples']}
        - **阴性样本**: {analysis_report['summary']['negative_samples']}

        ### 所有模型比较
        """

        for name, metrics in analysis_report['model_comparison'].items():
            report_text += f"- **{name}**: 准确率 = {metrics['accuracy']:.3f}, AUC = {metrics['auc']:.3f}\n"

        report_text += f"""
        ### 最佳模型详细评估
        """

        for class_name, metrics in analysis_report['detailed_metrics'].items():
            if class_name in ['健康', '糖尿病']:
                report_text += f"""
                **{class_name}类**:
                - 精确率: {metrics['precision']:.3f}
                - 召回率: {metrics['recall']:.3f}
                - F1分数: {metrics['f1-score']:.3f}
                - 支持度: {int(metrics['support'])}
                """

        report_text += """
        ### 临床建议
        """

        for i, recommendation in enumerate(analysis_report['recommendations'], 1):
            report_text += f"{i}. {recommendation}\n"

        st.markdown(report_text)

    with tab4:
        st.subheader("💾 下载结果")

        col1, col2 = st.columns(2)

        with col1:
            # 下载报告
            report_text = f"""
临床预测模型分析报告
================================

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

模型性能总结
----------------
最佳模型: {analysis_report['summary']['best_model']}
AUC得分: {analysis_report['summary']['auc']:.3f}
准确率: {analysis_report['summary']['accuracy']:.3f}
测试样本数: {analysis_report['summary']['total_samples']}

所有模型比较
"""

            for name, metrics in analysis_report['model_comparison'].items():
                report_text += f"- {name}: 准确率 = {metrics['accuracy']:.3f}, AUC = {metrics['auc']:.3f}\n"

            st.download_button(
                label="📄 下载分析报告 (TXT)",
                data=report_text,
                file_name=f"clinical_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

        with col2:
            # 下载最佳模型
            best_model_name = analysis_report['summary']['best_model']
            best_model = results[best_model_name]['model']

            if st.button("💾 保存最佳模型"):
                try:
                    model_path = save_model(best_model, f"best_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl")
                    st.success(f"✅ 模型已保存: {model_path}")
                except Exception as e:
                    st.error(f"❌ 模型保存失败: {str(e)}")

def instructions_page():
    st.header("📋 使用说明")

    st.markdown("""
    ## 🏥 临床预测模型Web系统使用指南

    ### 系统简介
    本系统是一个基于机器学习的糖尿病预测工具，可以根据患者的临床数据预测糖尿病风险。

    ### 使用步骤

    #### 1. 📊 数据上传
    - **准备数据**: 准备符合格式要求的CSV文件
    - **上传文件**: 在数据上传页面拖拽或选择CSV文件
    - **验证数据**: 系统会自动验证数据格式并显示预览
    - **数据清洗**: 可选择自动清洗数据（移除重复值、处理缺失值）

    #### 2. 🤖 模型配置
    - **选择模型**: 选择要训练的机器学习模型（逻辑回归、随机森林）
    - **调整参数**: 设置测试集比例和随机种子
    - **开始训练**: 点击"开始训练模型"按钮
    - **查看结果**: 训练完成后会显示结果摘要

    #### 3. 📈 结果分析
    - **性能概览**: 查看模型性能指标和比较
    - **可视化图表**: 查看ROC曲线、混淆矩阵、特征重要性
    - **详细报告**: 查看完整的分析报告
    - **下载结果**: 下载分析报告和训练好的模型

    ### 数据格式要求

    #### 必需列
    - `PatientID`: 患者唯一标识符（数值）
    - `Outcome`: 诊断结果（0=健康，1=糖尿病）

    #### 建议特征列
    - `Glucose`: 血糖浓度 (mg/dL)
    - `BloodPressure`: 血压 (mmHg)
    - `SkinThickness`: 皮肤厚度 (mm)
    - `Insulin`: 胰岛素水平 (μU/mL)
    - `BMI`: 体重指数 (kg/m²)
    - `DiabetesPedigreeFunction`: 糖尿病家族史函数
    - `Age`: 年龄 (岁)

    ### 模型说明

    #### 逻辑回归
    - **优点**: 计算速度快，结果可解释性强
    - **适用**: 线性关系明显的数据
    - **输出**: 概率值，易于解释

    #### 随机森林
    - **优点**: 处理非线性关系效果好，不易过拟合
    - **适用**: 复杂数据关系
    - **输出**: 特征重要性，便于理解影响因素

    ### 性能指标说明

    - **AUC (ROC曲线下面积)**: 模型区分能力，越接近1越好
    - **准确率**: 正确预测的比例
    - **精确率**: 预测为正例中实际为正例的比例
    - **召回率**: 实际正例中被正确预测的比例
    - **F1分数**: 精确率和召回率的调和平均值

    ### 注意事项

    1. **数据质量**: 确保数据准确、完整、无异常值
    2. **样本数量**: 建议至少50个样本以获得稳定结果
    3. **结果解释**: 模型结果仅供参考，不能替代专业医疗诊断
    4. **定期更新**: 建议定期用新数据重新训练模型

    ### 技术支持

    如有问题，请检查：
    - 数据格式是否正确
    - 网络连接是否正常
    - 浏览器是否支持现代Web标准

    ### 隐私声明

    - 本系统不会保存您的数据文件
    - 所有计算都在本地进行
    - 模型文件可自行下载保存
    - 建议不要上传包含个人隐私信息的数据
    """)

if __name__ == "__main__":
    main()