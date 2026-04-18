import json
import pickle

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.experimental import enable_iterative_imputer
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def process_csv(data):
    def convert_clinsig(value):
        if 'Likely_benign' in value or 'Benign' in value or 'Benign/Likely_benign' in value:
            return '0'
        elif 'Likely_pathogenic' in value or 'Pathogenic' in value or 'Pathogenic/Likely_pathogenic' in value:
            return '1'
        return value

    if 'CLNSIG' in data.columns:
        data['CLNSIG'] = data['CLNSIG'].astype(str)
        data['CLNSIG'] = data['CLNSIG'].apply(convert_clinsig)
    else:
        print("Warning: 'CLNSIG' column not found in the data.")
    return data


def reorder_columns(data):

    # 定义列的新顺序，这里只展示部分，你可以根据需要添加更多
    new_order = [
        # 基础信息10
        'Chr','Start','End','Ref','Alt','Categorical','Func.refGene','Gene.refGene','GeneDetail.refGene',
        'AAChange.refGene',

        # 其他工具预测2
        'RawScore','PHRED',

        # 功能预测分数12
        'MC', 'gdi', 'gdi_phred', 'rvis1', 'rvis2', 'lof_score',
        'SIFTval', 'PolyPhenVal', 'Grantham', 'regsnp_fpr', 'GC', 'CpG',
        # 剪切11
        'Dst2Splice', 'Dst2SplType', 'SpliceAI-acc-gain', 'SpliceAI-acc-loss',
        'SpliceAI-don-gain', 'SpliceAI-don-loss', 'MMSp_acceptorIntron',
        'MMSp_acceptor', 'MMSp_exon', 'MMSp_donor', 'MMSp_donorIntron',
        # 保守性评分10
        'priPhCons', 'mamPhCons', 'verPhCons', 'priPhyloP', 'mamPhyloP', 'verPhyloP',
        'GerpRS', 'GerpRSpval', 'GerpN', 'GerpS',

        # 调控和表观27
        'motifECount', 'motifEName', 'motifEScoreChng', 'motifDist', 'tOverlapMotifs',
        'EncH3K27Ac','EncH3K4Me1','EncH3K4Me3','EncExp','EncNucleo','EncOCC','EncOCCombPVal',
        'EncOCDNasePVal','EncOCFairePVal','EncOCpolIIPVal','EncOCctcfPVal','EncOCmycPVal',
        'EncOCDNaseSig','EncOCFaireSig','EncOCpolIISig','EncOCctcfSig','EncOCmycSig',
        'targetScan', 'mirSVR-Score','TFBS','TFBSPeaks','TFBSPeaksMax',

        # 生化17
        'molecular_weight',
        'equipotential_point', 'hydrophilic', 'hydrophobic', 'amphipathic ', 'cyclic',
        'essential', 'aromatic', 'aliphatic', 'nonpolar', 'polar_uncharged', 'acidic',
        'basic', 'sulfur', 'pka_cooh', 'pka_nh3', 'blosum100'
    ]

    label_column = ['CLNSIG']
    new_order = new_order + label_column
    if set(new_order) != set(data.columns):
        print("Warning: Column mismatch detected")
        missing = set(data.columns) - set(new_order)
        additional = set(new_order) - set(data.columns)
        if missing:
            print("Missing columns in new_order:", missing)
        if additional:
            print("Additional columns in new_order:", additional)

    data = data[new_order]
    return data

input_csv = '../cadd/hg37/SimonsSimplex/5_feature.csv'
output_csv = '../cadd/hg37/SimonsSimplex/6_hot_code.csv'
data = pd.read_csv(input_csv,low_memory=False)
data = process_csv(data)
data['Categorical'] = data['MC']
categorical_columns = ['MC','Dst2SplType','Domain','motifEName','targetScan']

label_encoders = {}
with open('label_encoders.pkl', 'rb') as file:
    label_encoders = pickle.load(file)

for column in categorical_columns:
    # Retrieve the label encoder for the current column
    le = label_encoders.get(column)

    # If a label encoder exists for this column, apply it
    if le:
        data[column] = le.fit_transform(data[column]) + 1
    else:
        # Handle the case where no label encoder exists for the column
        print(f"No label encoder found for column {column}")

data = reorder_columns(data)
data.replace({'': np.nan, '.': np.nan}, inplace=True)
data = data.fillna(np.nan)
data.columns = data.columns.astype(str)
data['CLNSIG'] = data['CLNSIG'].replace('-1', 0)
print(data['CLNSIG'].value_counts())
print(data.iloc[1,12:-1])
# 使用 IterativeImputer 和 BayesianRidge 进行缺失值填充
#imputer = IterativeImputer(estimator=HistGradientBoostingRegressor(), max_iter=10, random_state=0)
imputer = SimpleImputer(strategy='constant', fill_value=0)
data_to_impute = data.iloc[:,12:-1]
print(data_to_impute.columns)

data_to_impute.columns = data_to_impute.columns.astype(str)
# 将数据框转换为 NumPy 数组进行填充
data_imputed = imputer.fit_transform(data_to_impute)
joblib.dump(imputer, 'imputer.gz')
data_imputed = pd.DataFrame(data_imputed, columns=data_to_impute.columns)
data = pd.concat([data.iloc[:,:12],data_imputed, data[['CLNSIG']]], axis=1)

new_order = [
    # 功能预测分数12
    'MC', 'gdi', 'gdi_phred', 'rvis1', 'rvis2', 'lof_score',
    'SIFTval', 'PolyPhenVal', 'Grantham', 'regsnp_fpr', 'GC', 'CpG',
    # 剪切11
    'Dst2Splice', 'Dst2SplType', 'SpliceAI-acc-gain', 'SpliceAI-acc-loss',
    'SpliceAI-don-gain', 'SpliceAI-don-loss', 'MMSp_acceptorIntron',
    'MMSp_acceptor', 'MMSp_exon', 'MMSp_donor', 'MMSp_donorIntron',
    # 保守性评分10
    'priPhCons', 'mamPhCons', 'verPhCons', 'priPhyloP', 'mamPhyloP', 'verPhyloP',
    'GerpRS', 'GerpRSpval', 'GerpN', 'GerpS',
    # 调控和表观27
    'motifECount', 'motifEName', 'motifEScoreChng', 'motifDist', 'tOverlapMotifs',
    'EncH3K27Ac','EncH3K4Me1','EncH3K4Me3','EncExp','EncNucleo','EncOCC','EncOCCombPVal',
    'EncOCDNasePVal','EncOCFairePVal','EncOCpolIIPVal','EncOCctcfPVal','EncOCmycPVal',
    'EncOCDNaseSig','EncOCFaireSig','EncOCpolIISig','EncOCctcfSig','EncOCmycSig',
    'targetScan', 'mirSVR-Score','TFBS','TFBSPeaks','TFBSPeaksMax',

    # 生化17
    'molecular_weight',
    'equipotential_point', 'hydrophilic', 'hydrophobic', 'amphipathic ', 'cyclic',
    'essential', 'aromatic', 'aliphatic', 'nonpolar', 'polar_uncharged', 'acidic',
    'basic', 'sulfur', 'pka_cooh', 'pka_nh3', 'blosum100'
]

scaler = MinMaxScaler(feature_range=(0, 1))
data[new_order] = scaler.fit_transform(data[new_order])
joblib.dump(scaler, 'scaler.gz')
data.to_csv(output_csv, index=False)

new_order = [
    # 功能预测分数12
    'MC', 'gdi', 'gdi_phred', 'rvis1', 'rvis2', 'lof_score',
    'SIFTval', 'PolyPhenVal', 'Grantham', 'regsnp_fpr', 'GC', 'CpG',
    # 剪切8
    'Dst2Splice', 'SpliceAI-acc-gain', 'SpliceAI-acc-loss',
    'SpliceAI-don-gain', 'SpliceAI-don-loss',
    'MMSp_acceptor', 'MMSp_exon', 'MMSp_donor',
    # 保守性评分9
    'priPhCons', 'mamPhCons', 'verPhCons', 'priPhyloP', 'mamPhyloP', 'verPhyloP',
    'GerpRS', 'GerpN', 'GerpS',
    # 调控和表观13
    'motifEScoreChng',
    'EncH3K27Ac','EncH3K4Me1','EncH3K4Me3','EncExp','EncNucleo',
    'EncOCDNaseSig','EncOCFaireSig','EncOCpolIISig','EncOCctcfSig','EncOCmycSig',
    'mirSVR-Score','TFBSPeaksMax',

    # 生化8
    'molecular_weight',
    'equipotential_point','hydrophobic', 'cyclic',
    'sulfur', 'pka_cooh', 'pka_nh3', 'blosum100'
]