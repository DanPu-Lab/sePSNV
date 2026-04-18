import pandas as pd


# Step 1: 读取 VCF 文件并转换为 DataFrame
def read_vcf(vcf_file):
    with open(vcf_file, 'r') as f:
        lines = [line.strip() for line in f if not line.startswith('#')]  # 忽略元数据和标题行
    records = [line.split('\t') for line in lines]  # 按制表符分割每个变异记录
    # 创建 DataFrame，包含 VCF 的基本信息
    vcf_df = pd.DataFrame(records, columns=['CHROM', 'POS', 'ID', 'REF', 'ALT', 'QUAL', 'FILTER', 'INFO'])

    vcf_df[['MC', 'CLNSIG']] = vcf_df['INFO'].str.extract(r'MC=([^;]+);.*CLNSIG=([^;]+)')
    vcf_df['MC'] = vcf_df['MC'].str.replace('_variant', '', regex=False)
    return vcf_df


vcf_file_path = "../cadd/hg37/clinvar_2.vcf"
vcf_df = read_vcf(vcf_file_path)
# 将 POS 列转换为整数
vcf_df['POS'] = vcf_df['POS'].astype(int)

# Step 2: 读取 CSV 文件
csv_file_path = "../cadd/hg37/3_cadd.csv"
csv_df = pd.read_csv(csv_file_path)

# 确保连接列类型一致
vcf_df['CHROM'] = vcf_df['CHROM'].astype(str)  # 将染色体列转换为字符串类型
csv_df['Chrom'] = csv_df['#Chrom'].astype(str)
csv_df['Pos'] = csv_df['Pos'].astype(int)  # 将位置列转换为整数类型
csv_df['Ref'] = csv_df['Ref'].astype(str)  # 将参考碱基转换为字符串类型
csv_df['Alt'] = csv_df['Alt'].astype(str)  # 将替代碱基转换为字符串类型
csv_df['ConsDetail'] = csv_df['ConsDetail'].astype(str)  # 将 MC 列转换为字符串类型

# Step 3: 进行 left join
# 基于 'CHROM', 'POS', 'REF', 'ALT', 'MC' 进行合并
merged_df = pd.merge(vcf_df, csv_df, how='inner',
                     left_on=['CHROM', 'POS', 'REF', 'ALT', 'MC'],
                     right_on=['Chrom', 'Pos', 'Ref', 'Alt', 'ConsDetail'])

# 保存合并后的数据为新的 CSV 文件
merged_df.to_csv('../cadd/hg37/3.csv', index=False)

print("VCF 和 CSV 文件已成功合并为：merged_output.csv")
