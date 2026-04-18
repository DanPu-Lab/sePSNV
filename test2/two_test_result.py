import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.font_manager import FontProperties
from sklearn.metrics import auc, roc_auc_score, precision_recall_curve, accuracy_score, precision_score, recall_score, \
        f1_score, matthews_corrcoef, average_precision_score, roc_curve
from sklearn.model_selection import train_test_split

# 设置字体为Times New Roman
plt.rcParams['font.size'] = 6
# 指定字体路径
font_path = '/mnt/nfs/yuht/software/ARIAL.TTF'

# 创建FontProperties对象
font_prop = FontProperties(fname=font_path)
# 将自定义字体添加到matplotlib的字体管理器中
fm.fontManager.addfont(font_path)
# 更新rcParams以使用自定义字体作为默认字体
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

tool_color_dict = {
    'sePSNV': '#4C9BE6',  # 蓝色
    'PredictSNP2': '#4D4D9F',  # 浅橙色
    'CADD': '#87CEEB',  # 绿色
    'DANN': '#9FD1EE',  # 浅蓝色
    'FATHMM': '#BEE8E8',  # 浅紫色
    'FunSeq': '#E995C9',  # 青色
    'MetaLR': '#FC9871',  # 浅粉色
    'M-CAP': '#B0DC66',  # 灰色
    'ClinPred': '#75C8AE',  # 浅黄色
    'VARITY_R': '#98A9D0'  # 浅棕色
}


input_file = "../cadd/hg37/8_test_tool.csv"
#input_file = "../cadd/hg37/test2/7_test_tool_delete.csv"
data = pd.read_csv(input_file,low_memory=False)
tools=['PredictSNP2','CADD','DANN','FATHMM','FunSeq','Mscore']
data['PredictSNP2'] = data['PSNPS']
data['CADD'] = data['PHRED']
data['DANN'] = data['DANNS']
data['FATHMM'] = data['FATS']
data['FunSeq'] = data['FUNS']
pre_y = data['FUNE'].apply(lambda x:1 if x=='deleterious' else 0)
#pre_y = data['PHRED'].apply(lambda x:1 if x>15 else 0)
y = data['CLNSIG'] # 目标变量
y_pred_prob = data['FUNS']
y = pd.to_numeric(y, errors='coerce').values
y_pred_prob = pd.to_numeric(y_pred_prob, errors='coerce').values
mask = ~np.isnan(y) & ~np.isnan(y_pred_prob)
y = y[mask]
pre_y = pre_y[mask]
y_pred_prob = y_pred_prob[mask]
precision_curve, recall_curve, _ = precision_recall_curve(y, y_pred_prob)
auprc = auc(recall_curve, precision_curve)  # AUPRC
auc_score = roc_auc_score(y, y_pred_prob)  # AUC

acc = accuracy_score(y, pre_y)
precision = precision_score(y, pre_y)
recall = recall_score(y, pre_y)
f1 = f1_score(y, pre_y)
mcc = matthews_corrcoef(y, pre_y)
print(f'acc:{acc},prec:{precision},recall:{recall},\n f1:{f1},auc:{auc_score},auprc:{auprc},mcc:{mcc}')

# 生成二分类目标变量
y = data['CLNSIG']

# 用于保存 AUC 和 AUPRC 值
auc_scores = []
auprc_scores = []
plt.figure(figsize=(3.3,3.3),dpi=600)
# 遍历工具，计算 AUC 和 AUPRC
for tool in tools:
        y = pd.to_numeric(y, errors='coerce')
        y_pred_prob = data[tool]
        y_pred_prob = pd.to_numeric(y_pred_prob, errors='coerce')
        mask = ~np.isnan(y) & ~np.isnan(y_pred_prob)
        y = y[mask]
        y_pred_prob = y_pred_prob[mask]
        # 计算 ROC 曲线数据
        fpr, tpr, _ = roc_curve(y, y_pred_prob)
        auc = roc_auc_score(y, y_pred_prob)
        if tool == 'Mscore':
            tool = 'sePSNV'
        color = tool_color_dict.get(tool, 'skyblue')
        # 绘制该工具的 ROC 曲线
        plt.plot(fpr, tpr, label=f"{tool} (AUC = {auc:.3f})", color=color)

# 绘制对角线：代表随机猜测的基线
plt.plot([0, 1], [0, 1], 'k--', label="Chance")

# 图形美化
plt.xlabel('False positive rate', fontproperties=font_prop, fontsize=8)
plt.ylabel('True positive rate', fontproperties=font_prop, fontsize=8)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('./compare/auc1.png')
plt.close()
# 绘制 PR 曲线
plt.figure(figsize=(3.3,3.3),dpi=600)
for tool in tools:
        # 获取工具的预测概率
        y = pd.to_numeric(y, errors='coerce')
        y_pred_prob = data[tool]
        y_pred_prob = pd.to_numeric(y_pred_prob, errors='coerce')
        mask = ~np.isnan(y) & ~np.isnan(y_pred_prob)
        y = y[mask]
        y_pred_prob = y_pred_prob[mask]
        # 计算 PR 曲线数据
        precision, recall, _ = precision_recall_curve(y, y_pred_prob)
        auprc = average_precision_score(y, y_pred_prob)
        if tool == 'Mscore':
            tool = 'sePSNV'
        color = tool_color_dict.get(tool, 'skyblue')
        # 绘制该工具的 PR 曲线
        plt.plot(recall, precision, label=f"{tool} (AUPRC = {auprc:.3f})", color=color)

# 图形美化
plt.plot([0, 1], [1, 0], 'k--', label="Chance")
plt.xlabel('Recall', fontproperties=font_prop, fontsize=8)
plt.ylabel('Precision', fontproperties=font_prop, fontsize=8)
plt.legend(loc="lower left")

# 显示图形
plt.tight_layout()
plt.savefig('./compare/pr1.png')
plt.close()
