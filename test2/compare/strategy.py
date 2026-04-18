from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.font_manager import FontProperties

# 设置字体为Times New Roman
plt.rcParams['font.size'] = 6
# 指定字体路径
font_path = '/mnt/nfs/yuht/software/ARIAL.TTF'

# 创建FontProperties对象
font_prop = FontProperties(fname=font_path)
# 将自定义字体添加到matplotlib的字体管理器中
fm.fontManager.addfont(font_path)
# 更新rcParams以使用自定义字体作为默认字体
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

name = ['QS','CC','DF','DM','RE']
auc_score = [0.9948,0.9947,0.9942,0.9938,0.9943]
plt.figure(figsize=(5.5, 3.3),dpi=600)
plt.bar(name, auc_score,color = '#4C9BE6')
plt.xlabel("Ensemble strategy", fontsize=8)
plt.ylabel("AUC", fontsize=8)
plt.ylim(0.9930, 0.9960)  # 设置 Y 轴上限为 0.1
plt.savefig('./strategy.png')
plt.close()

# 绘制 AUC 和 AUPRC 的折线图
plt.figure(figsize=(12, 6))


auc_scores = [0.994747531632247,0.9955529889502499,0.9951218249739266,0.9950414214095292,0.9948609055439042
,0.9948401755528641,0.9947216843494262,0.9946423608164597,0.9945974476726608,0.9945329249785922
,0.9947463781292901,0.9946938459882527,0.9945270362357893,0.9946410089403828,0.9944203188443809
,0.9943942144112194,0.994408552379504,0.994503492285306,0.9943506972264131,0.9944319016304433
,0.9944038318339632,0.9944067853893054,0.9942903146528305,0.9942970189295712,0.9944113516446416
,0.9944987643926126,0.9944785156400673,0.9945594004429599,0.994598751792246,0.9946420081531352
,0.9946814733832867,0.99470405485678,0.9947096166512929,0.9947024090945994,0.9946385990743324
]
# AUC 曲线
plt.figure(figsize=(4.4, 2.64),dpi=600)
plt.plot(range(1, 36), auc_scores, marker='o', linestyle='-', color='#4C9BE6')
plt.xlabel("Number of base classifiers", fontsize=8)
plt.ylabel("AUC", fontsize=8)
plt.grid()
plt.savefig('./n.png')
plt.close()
