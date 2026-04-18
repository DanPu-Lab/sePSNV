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
input_file = "../cadd/hg37/7_train.csv"
data = pd.read_csv(input_file,low_memory=False)
# X, y = ...
X = data.drop(columns=list1).values  # 特征
y = data['CLNSIG'].values  # 目标变量
# 创建保存模型的文件夹
os.makedirs("models_hg37_1", exist_ok=True)

# 设置logging格式
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO,
    handlers=[logging.StreamHandler()]
)

# 1. 定义欠采样方法
sampling_methods = {
    #"CondensedNeighbour": CondensedNearestNeighbour(n_neighbors=3),
    "ClusterCentroids": ClusterCentroids(estimator=KMeans(n_clusters=5, n_init='auto')),
    "NearMiss-2": NearMiss(version=2),
    "NearMiss-1": NearMiss(version=1),
    "NearMiss-3": NearMiss(version=3),
    "RandomUnderSampler": RandomUnderSampler()
}

# 2. 定义基分类器
base_classifiers = {
    "NaiveBayes": GaussianNB(),
    "SVM": SVC(probability=True, random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "LogisticRegression": LogisticRegression(random_state=42,max_iter=500),
    "ANN": MLPClassifier(random_state=42, max_iter=500),
    "DecisionTree": DecisionTreeClassifier(random_state=42)
}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# 存储评估指标结果
metrics_results = defaultdict(lambda: defaultdict(list))

# 构建模型池
model_pool = []
model_predictions = {}
tqdm.write(f"{datetime.now()} - INFO - Training base classifiers...")
for method_name, sampler in tqdm(sampling_methods.items(), desc=f"Sampling Methods",
                                    leave=False):
    tqdm.write(f"{datetime.now()} - INFO - Using sampling method: {method_name}")
    # 对训练数据进行欠采样
    X_res, y_res = sampler.fit_resample(X_train, y_train)

    # 对于每种欠采样的数据集，使用不同的基分类器
    for clf_name, clf in tqdm(base_classifiers.items(),
                                desc=f"Training classifiers for {method_name}", leave=False):
        tqdm.write(f"{datetime.now()} - INFO - Training classifier: {clf_name} with sampling method: {method_name}")
        clf_copy = clone(clf)  # 克隆分类器，保证每折训练的独立性
        clf_copy.fit(X_res, y_res)

        # 保存基分类器和预测结果
        model_name = f"{method_name}_{clf_name}"
        model_pool.append((model_name, clf_copy))
        model_predictions[model_name] = clf_copy.predict(X_test)
        # 保存模型
        joblib.dump(clf_copy, f"models_hg37_1/{model_name}.pkl")

# 5. 计算多样性度量
tqdm.write(f"{datetime.now()} - INFO - Calculating diversity metrics...")
diversity_scores = {
    'QS': defaultdict(float)
}
n_models = len(model_pool)
for i in range(n_models):
    for j in range(i + 1, n_models):
        model_i_name, _ = model_pool[i]
        model_j_name, _ = model_pool[j]
        y_pred_i = model_predictions[model_i_name]
        y_pred_j = model_predictions[model_j_name]
        # 计算 N_00, N_01, N_10, N_11
        n00 = n01 = n10 = n11 = 0
        for yi, yj, yt in zip(y_pred_i, y_pred_j, y_test):
            if yi == yt and yj == yt:
                n11 += 1
            elif yi != yt and yj != yt:
                n00 += 1
            elif yi == yt and yj != yt:
                n10 += 1
            elif yi != yt and yj == yt:
                n01 += 1

        # 计算 DF, DM
        df = n00
        dm = n10 + n01
        qs = ((n11 * n00) - (n01 * n10)) / ((n11 * n00) + (n01 * n10) + 1e-9)
        # 将度量结果添加到多样性得分中
        diversity_scores['QS'][model_i_name] += qs
        diversity_scores['QS'][model_j_name] += qs

# 6. 基于多样性选择模型（选择前 4 个模型）
for i in range(1, len(model_pool) + 1):
    tqdm.write(f"{datetime.now()} - INFO - Selecting models based on diversity metrics - Num{i}...")
    selected_models = {}
    for method in diversity_scores.keys():
        sorted_models = sorted(diversity_scores[method].items(), key=lambda x: x[1], reverse=True)[:i]
        selected_models[method] = [(model_name, model) for model_name, model in model_pool if
                                model_name in dict(sorted_models)]

    # Without Selection - 使用所有模型
    #model_pool_WS = model_pool

    # 7. 构建不同集成策略的集成模型
    tqdm.write(f"{datetime.now()} - INFO - Building and training ensemble models - Num{i}...")
    ensemble_models = {
        "QS": VotingClassifier(estimators=selected_models['QS'], voting='soft')
    }

    # 训练集成模型并评估
    for strategy, ensemble in ensemble_models.items():
        tqdm.write(f"{datetime.now()} - INFO - Training ensemble model: {strategy} - Num{i}...")
        ensemble.fit(X_train, y_train)

        # 保存集成模型
        ensemble_model_name = f"Ensemble_{strategy}_{i}"
        joblib.dump(ensemble, f"models_hg37_1/{ensemble_model_name}.pkl")
        # 模型评估
        tqdm.write(f"{datetime.now()} - INFO - Evaluating ensemble model: {strategy} - Num{i}...")
        y_pred = ensemble.predict(X_test)
        y_proba = ensemble.predict_proba(X_test)[:, 1]

        # 计算评估指标
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        acc = accuracy_score(y_test, y_pred)
        # 存储当前折的评估指标
        metrics_results[strategy]['f1'].append(f1)
        metrics_results[strategy]['auc'].append(auc)
        metrics_results[strategy]['acc'].append(acc)

        # 显示当前策略的结果
        tqdm.write(
            f"{datetime.now()} - INFO - {strategy} - ACC Score: {acc:.4f}, - F1 Score: {f1:.4f}, AUC-ROC: {auc:.4f} - Num{i}")

# 8. 汇总不同集成策略的评估指标
tqdm.write(f"{datetime.now()} - INFO - Summary of cross-validation results:")
for strategy in metrics_results.keys():
    mean_f1 = np.mean(metrics_results[strategy]['f1'])
    mean_acc = np.mean(metrics_results[strategy]['acc'])
    mean_auc = np.mean(metrics_results[strategy]['auc'])
    std_f1 = np.std(metrics_results[strategy]['f1'])
    std_acc = np.std(metrics_results[strategy]['acc'])
    std_auc = np.std(metrics_results[strategy]['auc'])

    tqdm.write(f"{datetime.now()} - INFO - \n集成策略 {strategy} 的五倍交叉验证结果：")
    tqdm.write(f"{datetime.now()} - INFO - 平均 F1-Score: {mean_f1:.4f} ± {std_f1:.4f}")
    tqdm.write(f"{datetime.now()} - INFO - 平均 ACC-Score: {mean_acc:.4f} ± {std_acc:.4f}")
    tqdm.write(f"{datetime.now()} - INFO - 平均 AUC-ROC: {mean_auc:.4f} ± {std_auc:.4f}")
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(metrics_results[strategy]['AUC']) + 1), metrics_results[strategy]['AUC'], marker='o')
    plt.title('AUC vs Number of Base Classifiers')
    plt.xlabel('Number of Base Classifiers')
    plt.ylabel('AUC')
    plt.xticks(range(1, len(metrics_results[strategy]['AUC']) + 1))
    plt.grid()
    plt.savefig("AUC_vs_Num_Classifiers.png")
    plt.show()