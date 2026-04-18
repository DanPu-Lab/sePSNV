import pandas as pd
from sklearn.model_selection import train_test_split

input_file = "../cadd/hg37/7_test.csv"
data = pd.read_csv(input_file,low_memory=False)
X = data.drop(columns=['CLNSIG'])
y = data['CLNSIG'] # 目标变量
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.9, random_state=42)

df_resampled = pd.DataFrame(X_train, columns=X_train.columns)
df1_resampled = pd.DataFrame(X_test, columns=X_test.columns)
target_df = pd.DataFrame(y_train, columns=['CLNSIG'])
target1_df = pd.DataFrame(y_test, columns=['CLNSIG'])

df_resampled = pd.concat([df_resampled, target_df], axis=1)
df1_resampled = pd.concat([df1_resampled, target1_df], axis=1)
print(df_resampled)
print(df_resampled['CLNSIG'].value_counts())
df_resampled.to_csv("../cadd/hg37/8_train.csv",index=False)
df1_resampled.to_csv("../cadd/hg37/8_test.csv",index=False)
