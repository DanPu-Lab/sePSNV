import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


input_csv = '../cadd/hg37/6_hot_code.csv'
# 示例数据框，其中一些列是特征，一列是目标变量
df = pd.read_csv(input_csv,low_memory=False)
print(df.columns)
list = ['Chr','Start','End','Ref','Alt','Categorical','Func.refGene','Gene.refGene','GeneDetail.refGene',
        'AAChange.refGene','RawScore','PHRED','CLNSIG']

# 将特征和目标变量分开
X = df.drop(columns=list)  # 特征
y = df['CLNSIG']  # 目标变量

# 分割数据集为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# 使用随机森林模型评估特征重要度
print("====使用随机森林模型评估特征重要度===")
model = RandomForestRegressor(random_state=0)
model.fit(X_train, y_train)

# 获取特征重要度
print("=========获取特征重要度==========")
feature_importances = model.feature_importances_

# 创建一个包含特征名称和其重要度的数据框
feature_importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': feature_importances
})

# 按照重要度降序排列
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

# 打印特征重要度
print("特征重要度：")
print(feature_importance_df)

# 基于特征重要度筛选特征（例如选择重要度大于0.1的特征）
selected_features = feature_importance_df[feature_importance_df['Importance'] > 0.001]['Feature'].tolist()

print("\n选择的特征：")
print(selected_features)
file = "../cadd/hg37/feature.csv"
final = feature_importance_df
final.to_csv(file,index=False)