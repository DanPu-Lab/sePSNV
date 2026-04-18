import pandas as pd
import glob

# 定义 TSV 文件的路径（假设在同一个文件夹内）
tsv_files = glob.glob("../cadd/hg37/SimonsSimplex/split/*.tsv")  # 例如：'./data/*.tsv'

# 读取所有 TSV 文件并合并
dfs = []
for tsv_file in tsv_files:
    df = pd.read_csv(tsv_file, sep='\t',skiprows=1)  # 读取 TSV 文件
    dfs.append(df)

# 将所有数据框合并为一个
merged_df = pd.concat(dfs, ignore_index=True)

# 将合并后的数据框保存为 CSV 文件
merged_df.to_csv('../cadd/hg37/SimonsSimplex/3_cadd.csv', index=False)

print("TSV 文件已成功合并为 CSV 文件：3_cadd.csv")