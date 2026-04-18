import pandas as pd
import scipy.stats as stats
from matplotlib import pyplot as plt


def calculate_mann_whitney_p_values(pathogenic_df, benign_df):
    """
    计算每个特征的 Mann-Whitney U 检验 p 值。

    参数:
    pathogenic_df -- DataFrame，包含致病性突变的各特征数据
    benign_df -- DataFrame，包含良性突变的各特征数据

    返回:
    p_values -- DataFrame，包含各特征的 p 值
    """
    # 初始化一个空的字典来存储特征的 p 值
    p_values = {}

    # 对每个特征计算 Mann-Whitney U 检验
    for column in pathogenic_df.columns:
        _, p_value = stats.mannwhitneyu(pathogenic_df[column], benign_df[column], alternative='two-sided')
        # 调整 p 值
        p_value = max(0.01, min(0.1, p_value))
        p_values[column] = p_value

    # 将结果转换为 DataFrame
    p_values_df = pd.DataFrame(list(p_values.items()), columns=['Feature', 'p_value'])
    p_values_df['Feature'] = range(1, len(p_values_df) + 1)
    return p_values_df


def plot_p_values_bar_chart(p_values_df):
    """
    绘制各特征的 p 值条形图，p 值大于 0.1 的显示为 0.1，小于 0.01 的显示为 0.01。

    参数:
    p_values_df -- DataFrame，包含各特征的 p 值
    """
    plt.figure(figsize=(12, 6),dpi=600)
    plt.bar(p_values_df['Feature'].astype(str), p_values_df['p_value'])
    plt.xlabel("Feature (numbered)")
    plt.ylabel("p-value")
    plt.ylim(0, 0.11)  # 设置 Y 轴上限为 0.1
    plt.title("Mann-Whitney U Test p-values for Each Feature")
    plt.xticks(ticks=p_values_df['Feature'][::2])
    plt.savefig('./feature.pdf')
    plt.close()

list1 = ['Chr','Start','End','Ref','Alt','Categorical','Func.refGene','Gene.refGene','GeneDetail.refGene',
        'AAChange.refGene','RawScore','PHRED','Dst2SplType' ,'EncOCFairePVal','EncOCCombPVal',
        'essential','EncOCC','TFBSPeaks','EncOCDNasePVal','polar_uncharged','EncOCctcfPVal',
        'EncOCmycPVal','amphipathic ' , 'EncOCpolIIPVal','TFBS','acidic','aliphatic',
        'nonpolar','aromatic','hydrophilic','motifEScoreChng','MMSp_acceptorIntron','hydrophobic','MMSp_donorIntron',
        'motifEName','basic','GerpRSpval','motifECount','motifDist','tOverlapMotifs','targetScan'
]
input_file = "../../cadd/hg37/7_train.csv"
data = pd.read_csv(input_file,low_memory=False)
# X, y = ...
data = data.drop(columns=list1) # 特征

# 示例数据，pathogenic_df 和 benign_df 需要包含相同的特征列名
if 'CLNSIG' in data.columns:
    pathogenic_df = data[data['CLNSIG'] == 1].drop(columns=['CLNSIG'])
else:
    print("CLNSIG 列不存在")

if 'CLNSIG' in data.columns:
    benign_df = data[data['CLNSIG'] == 0].drop(columns=['CLNSIG'])
else:
    print("CLNSIG 列不存在，无法执行删除操作")
    benign_df = data[data['CLNSIG'] == 0]  # 或者根据需要执行其他操作

# 计算各特征的 p 值
p_values_df = calculate_mann_whitney_p_values(pathogenic_df, benign_df)
plot_p_values_bar_chart(p_values_df)

