import numpy as np
import pandas as pd
from numpy.linalg import eigh

# =========================
# 1. 读取数据
# =========================
df = pd.read_excel(
    r'D:\A-论文\绿色金融政策与企业绿色创新\处理数据\green\绿色创新导出数据1.xlsx'
)

df.columns = df.columns.astype(str).str.strip()

id_col = 'stkcd'
time_col = 'year'

# year 清洗
df[time_col] = (
    df[time_col].astype(str)
    .str.replace('年', '', regex=False)
    .str.strip()
)
df[time_col] = pd.to_numeric(df[time_col], errors='coerce')
df = df.dropna(subset=[time_col])
df[time_col] = df[time_col].astype(int)

indicator_cols = [c for c in df.columns if c not in [id_col, time_col]]

# 指标转数值
for col in indicator_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# =========================
# 2. 指标方向
# =========================
negative_cols = [
    'ENV_LiabilitiesDisclose_WasteWat',
    'ENV_LiabilitiesDisclose_CODEmiss',
    'ENV_LiabilitiesDisclose_SO2Emiss',
    'ENV_LiabilitiesDisclose_CO2Emiss',
    'ENV_LiabilitiesDisclose_SootDust',
    'ENV_LiabilitiesDisclose_IndSolid'
]

positive_cols = list(set(indicator_cols) - set(negative_cols))

# =========================
# 3. 按年份标准化
# =========================
df_std_list = []

for year, g in df.groupby(time_col):
    g_std = g.copy()
    for col in indicator_cols:
        xmin, xmax = g[col].min(), g[col].max()
        if pd.isna(xmin) or pd.isna(xmax) or xmax == xmin:
            g_std[col] = 1
        else:
            if col in positive_cols:
                g_std[col] = 1 + 2 * (g[col] - xmin) / (xmax - xmin)
            else:
                g_std[col] = 1 + 2 * (xmax - g[col]) / (xmax - xmin)
    df_std_list.append(g_std)

df_std = pd.concat(df_std_list, ignore_index=True)

# =========================
# 4. VHSD 权重
# =========================
H = np.zeros((len(indicator_cols), len(indicator_cols)))

for _, g in df_std.groupby(time_col):
    X = g[indicator_cols].fillna(0).values
    H += X.T @ X

eigvals, eigvecs = eigh(H)
phi = eigvecs[:, np.argmax(eigvals)]
phi = np.abs(phi) / np.sum(np.abs(phi))

# =========================
# 5. EM 权重
# =========================
C = df_std[indicator_cols].fillna(0).values
col_sum = C.sum(axis=0)
col_sum[col_sum == 0] = 1e-12
P = C / col_sum

P[P == 0] = 1e-12
E = - (P * np.log(P)).sum(axis=0) / np.log(len(P))
D = 1 - E
w_em = D / D.sum()

# =========================
# 6. 融合权重
# =========================
W = (phi + w_em) / 2

# =========================
# 7. 绿色创新指数
# =========================
df_std['GI_VHSD_EM'] = df_std[indicator_cols].fillna(0).values @ W

# =========================
# 8. 输出
# =========================
df_std[[id_col, time_col, 'GI_VHSD_EM']].to_excel(
    r'D:\A-论文\绿色金融政策与企业绿色创新\处理数据\企业绿色创新指数_VHSD_EM1.xlsx',
    index=False
)

pd.DataFrame({
    'indicator': indicator_cols,
    'VHSD': phi,
    'EM': w_em,
    'FinalWeight': W
}).to_excel(
    r'D:\A-论文\绿色金融政策与企业绿色创新\处理数据\指标权重_VHSD_EM1.xlsx',
    index=False
)
