import pandas as pd

vcf_file_path = "../cadd/hg37/ASD/ASD.csv"
vcf_df = pd.read_csv(vcf_file_path)
# 将 POS 列转换为整数
vcf_df['Start'] = vcf_df['Start'].astype(int)
vcf_df['Chr'] = vcf_df['Chr'].astype(str)  # 将染色体列转换为字符串类型
vcf_df.Chr = [str(i).replace('chr', '') if 'chr' in str(i) else str(i) for i in vcf_df.Chr.tolist()]
print(vcf_df)
# Step 2: 读取 CSV 文件
csv_file_path = "../cadd/hg37/ASD/3_cadd.csv"
csv_df = pd.read_csv(csv_file_path)
# 确保连接列类型一致
#list = ['synonymous','intron','missense','3_prime_UTR','splice_donor',
        #'splice_acceptor','5_prime_UTR','stop_lost']
list = ['missense']
csv_df['Chrom'] = csv_df['#Chrom'].astype(str)
csv_df['Pos'] = csv_df['Pos'].astype(int)  # 将位置列转换为整数类型
csv_df['Ref'] = csv_df['Ref'].astype(str)  # 将参考碱基转换为字符串类型
csv_df['Alt'] = csv_df['Alt'].astype(str)  # 将替代碱基转换为字符串类型
csv_df['ConsDetail'] = csv_df['ConsDetail'].astype(str)  # 将 MC 列转换为字符串类型
csv_df = csv_df[csv_df['ConsDetail'].isin(list) & csv_df['ConsDetail'].apply(lambda x: isinstance(x, (str)))]
# Step 3: 进行 left join
# 基于 'CHROM', 'POS', 'REF', 'ALT', 'MC' 进行合并
merged_df = pd.merge(vcf_df, csv_df, how='inner',
                     left_on=['Chr', 'Start', 'Ref', 'Alt'],
                     right_on=['Chrom', 'Pos', 'Ref', 'Alt'])

# 保存合并后的数据为新的 CSV 文件
merged_df.to_csv('../cadd/hg37/ASD/3.csv', index=False)
print(merged_df)
print("VCF 和 CSV 文件已成功合并为：merged_output.csv")
