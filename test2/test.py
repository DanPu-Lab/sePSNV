import pickle

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, precision_recall_curve, precision_score, \
        recall_score, auc, matthews_corrcoef

plk = '/mnt/nfs/yuht/test/pythonProject2/test2/models_hg37_1/Ensemble_QS_2.pkl'
# Load the model from a .pkl file
model = joblib.load(plk)
list1 = ['Chr','Start','End','Ref','Alt','Categorical','Func.refGene','Gene.refGene','GeneDetail.refGene',
        'AAChange.refGene','RawScore','PHRED','CLNSIG','Dst2SplType' ,'EncOCFairePVal','EncOCCombPVal',
        'essential','EncOCC','TFBSPeaks','EncOCDNasePVal','polar_uncharged','EncOCctcfPVal',
        'EncOCmycPVal','amphipathic ' , 'EncOCpolIIPVal','TFBS','acidic','aliphatic',
        'nonpolar','aromatic','hydrophilic','motifEScoreChng','MMSp_acceptorIntron','hydrophobic','MMSp_donorIntron',
        'motifEName','basic','GerpRSpval','motifECount','motifDist','tOverlapMotifs','targetScan'
]
input_file = "../cadd/hg37/8_train.csv"
data = pd.read_csv(input_file,low_memory=False)
# X, y = ...
X = data.drop(columns=list1).values  # 特征
y = data['CLNSIG'].values  # 目标变量
# Example: Using the loaded model for prediction
# Assuming your model is a classifier and X_test is your test data
# Replace X_test with your actual test data
pre_y = model.predict(X)
y_pred_prob = model.predict_proba(X)[:, 1]
data['Mscore'] = y_pred_prob
data['Mlable'] = pre_y
precision_curve, recall_curve, _ = precision_recall_curve(y, y_pred_prob)
auprc = auc(recall_curve, precision_curve)  # AUPRC
auc_score = roc_auc_score(y, y_pred_prob)  # AUC

acc = accuracy_score(y, pre_y)
precision = precision_score(y, pre_y)
recall = recall_score(y, pre_y)
f1 = f1_score(y, pre_y)
data.to_csv("../cadd/hg37/8_train1.csv",index=False)
mcc = matthews_corrcoef(y, pre_y)
print(f'acc:{acc},prec:{precision},recall:{recall},\n f1:{f1},auc:{auc_score},auprc:{auprc},mcc:{mcc}')

