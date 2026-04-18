import csv

import math
import vcfpy

def clean_clinvar_vcf(input_vcf, output_vcf):
    # 打开VCF文件
    reader = vcfpy.Reader.from_path(input_vcf)

    # 准备写入清理后的VCF文件
    writer = vcfpy.Writer.from_path(output_vcf, reader.header)

    # 遍历VCF文件中的所有记录
    for record in reader:
        # 过滤条件示例：删除未分类或可能良性的变异
        if 'CLNSIG' in record.INFO and 'CLNVC' in record.INFO and 'MC' in record.INFO:
            # 只保留致病性较高的变异（如'Pathogenic'或'Likely_pathogenic'）
            if any(sig in record.INFO['CLNSIG'] for sig in ['Likely_benign', 'Benign', 'Benign/Likely_benign',
                                 'Likely_pathogenic', 'Pathogenic', 'Pathogenic/Likely_pathogenic']):
                clnvc = record.INFO['CLNVC']
                if clnvc in ['single_nucleotide_variant']:
                    writer.write_record(record)

    # 关闭文件
    writer.close()
    reader.close()

# 输入和输出文件路径
input_vcf_path = '/mnt/nfs/yuht/test/pythonProject2/cadd/hg37/clinvar_20241021.vcf'
output_vcf_path = '/mnt/nfs/yuht/test/pythonProject2/cadd/hg37/clinvar_1.vcf'

# 调用函数清理VCF文件
#clean_clinvar_vcf(input_vcf_path, output_vcf_path)

def extract_columns_from_vcf(input_vcf, output_vcf):
    # 打开VCF文件
    reader = vcfpy.Reader.from_path(input_vcf)

    # 创建输出VCF文件的写入器，保留原有的头信息
    writer = vcfpy.Writer.from_path(output_vcf, reader.header)

    # 遍历VCF文件中的所有记录
    for record in reader:
        # 提取所需字段
        chrom = record.CHROM
        pos = record.POS
        ref = record.REF
        alt = record.ALT  # ALT 是一个列表，直接保留
        # 提取CLNSIG（致病性），如果不存在则跳过该记录
        clnsig = record.INFO.get('CLNSIG', None)
        # 检查MC字段中的突变类型
        mc_values = record.INFO['MC']

        # 确保MC字段为列表格式，若不是列表则转换
        if not isinstance(mc_values, list):
            mc_values = [mc_values]

        # 遍历所有MC值
        for mc in mc_values:
            # 分割MC值以获取所有类型
            mutation_types = {part.split('|')[1] for part in mc.split(',') if 'SO:' in part}
        if clnsig:
            # 只保留有CLNSIG的记录
            new_info = {
                'MC':mutation_types,
                'CLNSIG': clnsig,
            }
            # 创建一个新的VCF记录，保留提取的字段
            new_record = vcfpy.Record(
                CHROM=chrom,
                POS=pos,
                ID=record.ID,
                REF=ref,
                ALT=alt,
                QUAL=record.QUAL,
                FILTER=record.FILTER,
                INFO=new_info,  # 只保留提取的INFO字段
                FORMAT=record.FORMAT,
                calls=record.calls  # 保留所有的样本信息
            )

            # 写入新的VCF记录
            writer.write_record(new_record)

    # 关闭写入器
    writer.close()
    print(f"提取完成，已写入: {output_vcf}")

# 调用函数
#extract_columns_from_vcf(output_vcf_path, '/mnt/nfs/yuht/test/pythonProject2/cadd/hg37/clinvar_2.vcf')


def split_vcf(input_vcf, output_prefix, num_splits=6):
    # 打开VCF文件读取器
    reader = vcfpy.Reader.from_path(input_vcf)

    # 计算每份VCF文件包含的记录数
    records = list(reader)  # 将所有记录读入内存
    total_records = len(records)
    #num_splits = math.ceil(total_records / 5000)
    records_per_split = math.ceil(total_records / num_splits)


    # 将VCF记录分成num_splits份
    for i in range(num_splits):
        output_vcf = f"{output_prefix}_part{i + 1}.vcf"
        # 创建输出VCF文件写入器
        writer = vcfpy.Writer.from_path(output_vcf, reader.header)

        # 获取该份的记录
        split_records = records[i * records_per_split: (i + 1) * records_per_split]

        # 写入该份记录
        for record in split_records:
            writer.write_record(record)

        # 关闭写入器
        writer.close()

    print(f"VCF文件已拆分为{num_splits}份。")


# 调用函数，假设输入的VCF文件是 "input.vcf"
split_vcf('/mnt/nfs/yuht/test/pythonProject2/cadd/hg37/8_train.vcf', '/mnt/nfs/yuht/test/pythonProject2/cadd/hg37/8_train', num_splits=8)

