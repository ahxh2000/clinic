# data_validator.py
import pandas as pd
import numpy as np

def validate_csv_format(df):
    """
    验证CSV文件格式
    """
    validation_result = {
        'is_valid': True,
        'errors': [],
        'warnings': [],
        'info': {}
    }

    # 检查是否为空
    if df.empty:
        validation_result['is_valid'] = False
        validation_result['errors'].append("文件为空或格式错误")
        return validation_result

    # 检查必需列
    required_columns = ['PatientID', 'Outcome']
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        validation_result['is_valid'] = False
        validation_result['errors'].append(f"缺少必需列: {', '.join(missing_columns)}")

    # 检查数据类型
    if 'PatientID' in df.columns:
        if not pd.api.types.is_numeric_dtype(df['PatientID']):
            validation_result['warnings'].append("PatientID列应该是数值类型")

    if 'Outcome' in df.columns:
        if not pd.api.types.is_numeric_dtype(df['Outcome']):
            validation_result['warnings'].append("Outcome列应该是数值类型（0或1）")
        else:
            unique_values = df['Outcome'].unique()
            if not all(val in [0, 1] for val in unique_values):
                validation_result['warnings'].append("Outcome列应该只包含0和1")

    # 检查数值列
    numeric_columns = ['Glucose', 'BloodPressure', 'SkinThickness',
                      'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

    existing_numeric = [col for col in numeric_columns if col in df.columns]
    if len(existing_numeric) < len(numeric_columns):
        missing_numeric = set(numeric_columns) - set(existing_numeric)
        validation_result['warnings'].append(f"建议包含以下数值特征: {', '.join(missing_numeric)}")

    # 数据质量检查
    if validation_result['is_valid']:
        # 缺失值检查
        missing_values = df.isnull().sum()
        if missing_values.sum() > 0:
            validation_result['warnings'].append("发现缺失值，建议处理缺失数据")

        # 重复值检查
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            validation_result['warnings'].append(f"发现{duplicates}行重复数据")

        # 基本统计信息
        validation_result['info'] = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': int(missing_values.sum()),
            'duplicate_rows': int(duplicates),
            'feature_columns': len([col for col in df.columns if col not in ['PatientID', 'Outcome']])
        }

    return validation_result

def generate_sample_data():
    """
    生成示例数据
    """
    np.random.seed(42)
    n_samples = 100

    # 生成符合糖尿病数据集特征的示例数据
    data = {
        'PatientID': range(1, n_samples + 1),
        'Glucose': np.random.normal(120, 30, n_samples).clip(0, 200),
        'BloodPressure': np.random.normal(70, 12, n_samples).clip(0, 122),
        'SkinThickness': np.random.normal(20, 10, n_samples).clip(0, 60),
        'Insulin': np.random.normal(80, 100, n_samples).clip(0, 500),
        'BMI': np.random.normal(32, 6, n_samples).clip(15, 50),
        'DiabetesPedigreeFunction': np.random.exponential(0.5, n_samples).clip(0, 2.5),
        'Age': np.random.normal(35, 12, n_samples).clip(10, 80)
    }

    df = pd.DataFrame(data)

    # 基于特征生成合理的Outcome值
    risk_score = (
        (df['Glucose'] > 140) * 0.3 +
        (df['BMI'] > 30) * 0.2 +
        (df['Age'] > 45) * 0.2 +
        (df['DiabetesPedigreeFunction'] > 1.0) * 0.15 +
        (df['Insulin'] > 150) * 0.15
    )

    # 添加一些随机性
    noise = np.random.normal(0, 0.2, n_samples)
    risk_score = risk_score + noise

    df['Outcome'] = (risk_score > 0.5).astype(int)

    return df

def get_data_format_description():
    """
    获取数据格式说明
    """
    description = """
    ## 数据格式要求

    ### 必需列
    - **PatientID**: 患者唯一标识符（数值）
    - **Outcome**: 诊断结果（0=健康，1=糖尿病）

    ### 建议的特征列
    - **Glucose**: 血糖浓度 (mg/dL)
    - **BloodPressure**: 血压 (mmHg)
    - **SkinThickness**: 皮肤厚度 (mm)
    - **Insulin**: 胰岛素水平 (μU/mL)
    - **BMI**: 体重指数 (kg/m²)
    - **DiabetesPedigreeFunction**: 糖尿病家族史函数
    - **Age**: 年龄 (岁)

    ### 文件要求
    - 格式：CSV文件
    - 编码：UTF-8
    - 第一行：列名
    - 数据行数：至少10行

    ### 数据质量建议
    - 无缺失值
    - 无重复行
    - 数值列应为有效数值
    - Outcome列只包含0和1
    """
    return description

def clean_data(df):
    """
    数据清洗
    """
    cleaned_df = df.copy()

    # 移除重复行
    initial_rows = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates()
    removed_duplicates = initial_rows - len(cleaned_df)

    # 处理缺失值
    numeric_columns = cleaned_df.select_dtypes(include=[np.number]).columns
    cleaned_df[numeric_columns] = cleaned_df[numeric_columns].fillna(cleaned_df[numeric_columns].median())

    # 移除异常值（使用IQR方法）
    for col in numeric_columns:
        if col not in ['PatientID', 'Outcome']:
            Q1 = cleaned_df[col].quantile(0.25)
            Q3 = cleaned_df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            cleaned_df[col] = cleaned_df[col].clip(lower_bound, upper_bound)

    return cleaned_df, {
        'removed_duplicates': removed_duplicates,
        'final_rows': len(cleaned_df)
    }