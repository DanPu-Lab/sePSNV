import os
import time

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, accuracy_score
from imblearn.under_sampling import RandomUnderSampler, NearMiss, ClusterCentroids, TomekLinks, \
    CondensedNearestNeighbour
from sklearn.ensemble import VotingClassifier
from sklearn.base import clone
from collections import defaultdict
from tqdm import tqdm
import logging
from datetime import datetime
# 假设 X, y 已经准备好
list1 = ['Chr','Start','End','Ref','Alt','Categorical','Func.refGene','Gene.refGene','GeneDetail.refGene',
        'AAChange.refGene','RawScore','PHRED','CLNSIG','Dst2SplType' ,'EncOCFairePVal','EncOCCombPVal',
        'essential','EncOCC','TFBSPeaks','EncOCDNasePVal','polar_uncharged','EncOCctcfPVal',
        'EncOCmycPVal','amphipathic ' , 'EncOCpolIIPVal','TFBS','acidic','aliphatic',
        'nonpolar','aromatic','hydrophilic','motifEScoreChng','MMSp_acceptorIntron','hydrophobic','MMSp_donorIntron',
        'motifEName','basic','GerpRSpval','motifECount','motifDist','tOverlapMotifs','targetScan'
]
input_file = "../../cadd/hg37/7_train.csv"
data = pd.read_csv(input_file,low_memory=False)
# X, y = ...
X = data.drop(columns=list1).values  # 特征
y = data['CLNSIG'].values  # 目标变量
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 用于保存每个 i 对应的 AUC 值
auc_scores = []

# 计算每个模型的 AUC
for i in range(1, 36):
        plk = f'/mnt/nfs/yuht/test/pythonProject2/test2/models_hg37_1/Ensemble_QS_{i}.pkl'

        # 加载模型
        model = joblib.load(plk)

        # 进行预测并计算 AUC
        y_pred_prob = model.predict_proba(X_test)[:, 1]
        auc_score = roc_auc_score(y_test, y_pred_prob)
        auc_scores.append(auc_score)

        print(f'i:{i}, auc:{auc_score}')

# 绘制折线图
plt.figure(figsize=(10, 6))
plt.plot(range(1, 36), auc_scores, marker='o', linestyle='-', color='b')
plt.xlabel("i")
plt.ylabel("AUC")
plt.title("AUC Scores for Models Ensemble_QS_1 to Ensemble_QS_35")
plt.grid()
plt.show()