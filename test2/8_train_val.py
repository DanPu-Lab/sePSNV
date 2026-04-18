import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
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
os.makedirs("models_hg37", exist_ok=True)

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

# 3. 设置五倍交叉验证
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 存储评估指标结果
metrics_results = defaultdict(lambda: defaultdict(list))

# 4. 五倍交叉验证
for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y)):
    tqdm.write(f"{datetime.now()} - INFO - Fold {fold_idx + 1} started...")

    # 拆分训练集和测试集
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    # 构建模型池
    model_pool = []
    model_predictions = {}

    tqdm.write(f"{datetime.now()} - INFO - Training base classifiers for Fold {fold_idx + 1}...")
    for method_name, sampler in tqdm(sampling_methods.items(), desc=f"Sampling Methods for Fold {fold_idx + 1}",
                                     leave=False):
        tqdm.write(f"{datetime.now()} - INFO - Using sampling method: {method_name}")
        # 对训练数据进行欠采样
        X_res, y_res = sampler.fit_resample(X_train, y_train)

        # 对于每种欠采样的数据集，使用不同的基分类器
        for clf_name, clf in tqdm(base_classifiers.items(),
                                  desc=f"Training classifiers for {method_name} in Fold {fold_idx + 1}", leave=False):
            tqdm.write(f"{datetime.now()} - INFO - Training classifier: {clf_name} with sampling method: {method_name}")
            clf_copy = clone(clf)  # 克隆分类器，保证每折训练的独立性
            clf_copy.fit(X_res, y_res)

            # 保存基分类器和预测结果
            model_name = f"{method_name}_{clf_name}_fold_{fold_idx + 1}"
            model_pool.append((model_name, clf_copy))
            model_predictions[model_name] = clf_copy.predict(X_test)

            # 保存模型
            joblib.dump(clf_copy, f"models_hg37/{model_name}.pkl")

    # 5. 计算多样性度量
    tqdm.write(f"{datetime.now()} - INFO - Calculating diversity metrics for Fold {fold_idx + 1}...")
    diversity_scores = {
        'QS': defaultdict(float),
        'CC': defaultdict(float),
        'DF': defaultdict(float),
        'DM': defaultdict(float),
        'RE': defaultdict(float)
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

            # 计算 QS, CC, DF, DM, RE
            qs = ((n11 * n00) - (n01 * n10)) / ((n11 * n00) + (n01 * n10) + 1e-9)  # 避免除零
            cc = ((n11 * n00) - (n01 * n10)) / (np.sqrt((n11 + n01) * (n10 + n00) * (n11 + n10) * (n01 + n00)) + 1e-9)
            df = n00
            dm = n10 + n01
            re = (n01 + n10) / (n00 + 1e-9)

            # 将度量结果添加到多样性得分中
            diversity_scores['QS'][model_i_name] += qs
            diversity_scores['QS'][model_j_name] += qs

            diversity_scores['CC'][model_i_name] += cc
            diversity_scores['CC'][model_j_name] += cc

            diversity_scores['DF'][model_i_name] += df
            diversity_scores['DF'][model_j_name] += df

            diversity_scores['DM'][model_i_name] += dm
            diversity_scores['DM'][model_j_name] += dm

            diversity_scores['RE'][model_i_name] += re
            diversity_scores['RE'][model_j_name] += re

    # 6. 基于多样性选择模型（选择前 4 个模型）
    tqdm.write(f"{datetime.now()} - INFO - Selecting models based on diversity metrics for Fold {fold_idx + 1}...")
    selected_models = {}
    for method in diversity_scores.keys():
        sorted_models = sorted(diversity_scores[method].items(), key=lambda x: x[1], reverse=True)[:4]
        selected_models[method] = [(model_name, model) for model_name, model in model_pool if
                                   model_name in dict(sorted_models)]

    # Without Selection - 使用所有模型
    #model_pool_WS = model_pool

    # 7. 构建不同集成策略的集成模型
    tqdm.write(f"{datetime.now()} - INFO - Building and training ensemble models for Fold {fold_idx + 1}...")
    ensemble_models = {
        #"WS": VotingClassifier(estimators=model_pool_WS, voting='soft'),  # Without Selection (WS)
        "QS": VotingClassifier(estimators=selected_models['QS'], voting='soft'),  # Based on QS
        "CC": VotingClassifier(estimators=selected_models['CC'], voting='soft'),  # Based on CC
        "DF": VotingClassifier(estimators=selected_models['DF'], voting='soft'),  # Based on DF
        "DM": VotingClassifier(estimators=selected_models['DM'], voting='soft'),  # Based on DM
        "RE": VotingClassifier(estimators=selected_models['RE'], voting='soft')  # Based on RE
    }

    # 训练集成模型并评估
    for strategy, ensemble in ensemble_models.items():
        tqdm.write(f"{datetime.now()} - INFO - Training ensemble model: {strategy} for Fold {fold_idx + 1}...")
        ensemble.fit(X_train, y_train)

        # 保存集成模型
        ensemble_model_name = f"Ensemble_{strategy}_fold_{fold_idx + 1}"
        joblib.dump(ensemble, f"models_hg37/{ensemble_model_name}.pkl")

        # 模型评估
        tqdm.write(f"{datetime.now()} - INFO - Evaluating ensemble model: {strategy} for Fold {fold_idx + 1}...")
        y_pred = ensemble.predict(X_test)
        y_proba = ensemble.predict_proba(X_test)[:, 1]

        # 计算评估指标
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        # 存储当前折的评估指标
        metrics_results[strategy]['f1'].append(f1)
        metrics_results[strategy]['auc'].append(auc)

        # 显示当前策略的结果
        tqdm.write(
            f"{datetime.now()} - INFO - {strategy} - Fold {fold_idx + 1} - F1 Score: {f1:.4f}, AUC-ROC: {auc:.4f}")

# 8. 汇总不同集成策略的评估指标
tqdm.write(f"{datetime.now()} - INFO - Summary of cross-validation results:")
for strategy in metrics_results.keys():
    mean_f1 = np.mean(metrics_results[strategy]['f1'])
    mean_auc = np.mean(metrics_results[strategy]['auc'])
    std_f1 = np.std(metrics_results[strategy]['f1'])
    std_auc = np.std(metrics_results[strategy]['auc'])

    tqdm.write(f"{datetime.now()} - INFO - \n集成策略 {strategy} 的五倍交叉验证结果：")
    tqdm.write(f"{datetime.now()} - INFO - 平均 F1-Score: {mean_f1:.4f} ± {std_f1:.4f}")
    tqdm.write(f"{datetime.now()} - INFO - 平均 AUC-ROC: {mean_auc:.4f} ± {std_auc:.4f}")