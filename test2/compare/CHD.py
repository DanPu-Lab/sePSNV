import pandas as pd
import scipy.stats as stats
import numpy as np
import matplotlib.pyplot as plt

def mann_whitney_test(patient_scores, control_scores):
    """
    对患者组与对照组评分进行 Mann-Whitney U 检验。

    参数:
    patient_scores -- 患者组评分列表或数组
    control_scores -- 对照组评分列表或数组

    返回:
    p 值
    """
    u_statistic, p_value = stats.mannwhitneyu(patient_scores, control_scores, alternative='two-sided')
    return p_value


# 模拟数据集
chd_data = pd.read_csv("../../cadd/hg37/CHD/7_val.csv",index_col=0);
asd_data = pd.read_csv("../../cadd/hg37/ASD/7_val.csv",index_col=0);
control_data = pd.read_csv("../../cadd/hg37/SimonsSimplex/7_val.csv",index_col=0);

# 使用 NNP 算法计算每组突变的致病性评分
chd_scores = chd_data['PHRED']
asd_scores = asd_data['PHRED']
control_scores = control_data['PHRED']

# 进行 Mann-Whitney U 检验，计算 p 值
p_value_chd = mann_whitney_test(chd_scores, control_scores)
p_value_asd = mann_whitney_test(asd_scores, control_scores)

# 打印和展示结果
print(f"CHD 患者组 vs. 对照组的 p 值: {p_value_chd}")
print(f"ASD 患者组 vs. 对照组的 p 值: {p_value_asd}")

# 可视化评分分布
plt.figure(figsize=(10, 6))
plt.hist(chd_scores, bins=30, alpha=0.5, label="CHD Patients")
plt.hist(asd_scores, bins=30, alpha=0.5, label="ASD Patients")
plt.hist(control_scores, bins=30, alpha=0.5, label="Control Group")
plt.xlabel("NNP Score")
plt.ylabel("Frequency")
plt.legend()
plt.title("Distribution of NNP Scores for Patients and Control Group")
plt.show()
