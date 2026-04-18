import pickle

import joblib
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
list2 = ['molecular_weight',
    'equipotential_point','hydrophobic', 'cyclic',
    'sulfur', 'pka_cooh', 'pka_nh3', 'blosum100']
list1 = list1 + list2
input_file = "../../cadd/hg37/7_train.csv"
data1 = pd.read_csv(input_file,low_memory=False)
# X, y = ...
X_train = data1.drop(columns=list1).values  # 特征
y_train = data1['CLNSIG'].values  # 目标变量
# Example: Using the loaded model for prediction
# Assuming your model is a classifier and X_test is your test data
# Replace X_test with your actual test data
input_file = "../../cadd/hg37/8_train.csv"
data2 = pd.read_csv(input_file,low_memory=False)
# X, y = ...
X_test = data2.drop(columns=list1).values  # 特征
y_test = data2['CLNSIG'].values  # 目标变量
model.fit(X_train,y_train)
pre_y = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]
precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_prob)
auprc = auc(recall_curve, precision_curve)  # AUPRC
auc_score = roc_auc_score(y_test, y_pred_prob)  # AUC

acc = accuracy_score(y_test, pre_y)
precision = precision_score(y_test, pre_y)
recall = recall_score(y_test, pre_y)
f1 = f1_score(y_test, pre_y)
#data.to_csv("../cadd/hg37/SimonsSimplex/7_val.csv")
mcc = matthews_corrcoef(y_test, pre_y)
print("no_调控")
print(f'acc:{acc},prec:{precision},recall:{recall},\n f1:{f1},auc:{auc_score},auprc:{auprc},mcc:{mcc}')

