import pandas as pd

file1 = "../cadd/hg37/test2/3.csv"
file2 = "../cadd/hg37/test2/test2.hg19_multianno.csv"

df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)
print(df1)
df1['#Chrom'] = df1['Chr']
df1['Pos'] = df1['Start']
df1['Alt'] = df1['ALT']
df1['Ref'] = df1['REF']
df1['Chrom'] = df1['#Chrom'].astype(str)
df1['Pos'] = df1['Pos'].astype(int)  # 将位置列转换为整数类型
df1['Ref'] = df1['Ref'].astype(str)  # 将参考碱基转换为字符串类型
df1['Alt'] = df1['Alt'].astype(str)  # 将替代碱基转换为字符串类型

df2['Chrom'] = df2['Chr'].astype(str)
df2['Pos'] = df2['Start'].astype(int)  # 将位置列转换为整数类型
df2['Ref'] = df2['Ref'].astype(str)  # 将参考碱基转换为字符串类型
df2['Alt'] = df2['Alt'].astype(str)  # 将替代碱基转换为字符串类型

df = pd.merge(df2,df1,how="inner",left_on=['Chrom', 'Pos', 'Ref', 'Alt']
         , right_on=['Chrom', 'Pos', 'Ref', 'Alt'])
df = df.drop(columns=['Chrom','Pos','CHROM','POS','REF','ALT'
              ,'#Chrom','Type','Length','AnnoType','Consequence','ConsScore','ConsDetail'
,'GeneID','FeatureID','GeneName','CCDS','Intron','Exon','SIFTcat','PolyPhenCat'])
#df = df.drop(columns=['Chrom','Pos','CHROM','POS','ID','REF','ALT','QUAL','FILTER','INFO'
              #,'#Chrom','Type','Length','AnnoType','Consequence','ConsScore','ConsDetail'
#,'GeneID','FeatureID','GeneName','CCDS','Intron','Exon','SIFTcat','PolyPhenCat'])

df.to_csv("../cadd/hg37/test2/4.csv",index=False)