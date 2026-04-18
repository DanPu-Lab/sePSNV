import pandas as pd

# Read the VCF file and skip the header line
vcf_data = pd.read_csv('/mnt/nfs/yuht/test/pythonProject2/cadd/hg37/test.vcf', sep='\t', comment='#', header=None)
df = pd.read_csv('../cadd/hg37/8_train1.csv',low_memory=False)
# Define column names for the VCF columns
vcf_data.columns = ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"]
print(vcf_data)
# Extract the columns needed directly and parse the INFO column for specific fields
def extract_info_field(info_str, field_name):
    info_dict = {}
    for item in info_str.split(';'):
        if '=' in item:
            key, value = item.split('=', 1)  # Split on the first '=' only
            info_dict[key] = value
    return info_dict.get(field_name, None)

# Add extracted fields to the DataFrame as separate columns
vcf_data['PSNPS'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'PSNPS'))
vcf_data['PSNPE'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'PSNPE'))
vcf_data['CADDS'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'CADDS'))
vcf_data['CADDE'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'CADDE'))
vcf_data['DANNS'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'DANNS'))
vcf_data['DANNE'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'DANNE'))
vcf_data['FATS'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'FATS'))
vcf_data['FATE'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'FATE'))
vcf_data['FUNS'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'FUNS'))
vcf_data['FUNE'] = vcf_data['INFO'].apply(lambda x: extract_info_field(x, 'FUNE'))

# Select only the required columns
selected_columns = vcf_data[['CHROM', 'POS', 'REF', 'ALT', 'PSNPS',
                             'PSNPE','CADDS', 'CADDE','DANNS','DANNE','FATS','FATE','FUNS','FUNE']]

df = pd.merge(df,vcf_data,how="left",left_on=['Chr', 'Start', 'Ref', 'Alt']
         , right_on=['CHROM', 'POS', 'REF', 'ALT'])
df = df.drop(columns=['CHROM','POS','REF','ALT'])
# Display the selected columns
print(df)
df.to_csv('../cadd/hg37/8_test_tool.csv',index=False)
