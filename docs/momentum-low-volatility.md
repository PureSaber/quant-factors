# 因子实验｜已有动量后，波动率还能提供什么信息？

假设我们已按近 20 日涨幅给股票排序，想知道波动率中与涨幅不重复的部分，是否也和未来收益相关。先研究每个交易日不同股票之间的排序关系，再决定是否值得做组合回放。

| 因子 | 计算方式 | 本例假设 |
|---|---|---|
| `momentum_20d` | 当日收盘价除以 20 个交易日前的收盘价，再减 1 | 涨幅越高，评分越高 |
| `volatility_20d` | 20 个收盘到收盘日收益的样本标准差乘以 √252 | 波动率越低，评分越高 |

连续行情下，两者都需要 21 个收盘价。库按小数返回原值。第二个因子的低波假设对应波动率与未来收益负相关。名称和家族标签都不会自动反转方向。

## 可复现实验

在[安装本仓](../README.md)的环境里运行以下 Python 代码。固定随机种子生成 8 只证券、90 个工作日的模拟收盘价，全程在内存计算。这里的工作日仅用于构造样例。

~~~python
import numpy as np
import pandas as pd
from quant_factors.research import factor_report

rng = np.random.default_rng(42)
dates = pd.bdate_range("2024-01-01", periods=90)
prices = pd.DataFrame([
    {"date": day, "symbol": str(i), "close": price}
    for i in range(8)
    for day, price in zip(dates, 100 * np.exp(rng.normal(0, 0.01, 90).cumsum()))
])
report = factor_report(
    prices,
    ["momentum_20d", "volatility_20d"],
    baseline_names=("momentum_20d",),
    horizons=(1, 5, 20),
    cutoff="2024-06-01",
)
print(pd.DataFrame(report["incremental"]).to_string(index=False))
~~~

应得到三行，`horizon` 为 1、5、20。两组有效截面数量均依次为 69、65、50。以 5 日为例，90 日扣除前 20 日预热和最后 5 日未成熟的标签，剩下 65 日。若使用文件配置，`baseline_names` 对应 YAML 的 `baseline_factors`，其中的名称也要在 `factors` 中。

## 怎么读结果

1. **原始关系**　`raw_rank_ic` 汇总每天原始波动率与未来收益的截面秩相关。
2. **剔除共同部分**　每天用截距和动量线性回归波动率，用残差重新计算秩相关，得到 `residual_rank_ic`。它检验的是剔除线性关系后还剩下的排序信息。
3. **确认样本一致**　先比较 `raw_sessions` 和 `residual_sessions`。缺失值可能使两组使用不同日期或股票。对历史数据，应重新在同一组有效证券和日期上比较。空值表示无法计算。

模拟数据只用于验证输入和输出。换用真实数据时，先固定预测期、方向、候选集合和截止日。按年份检查稳定性，检查与行业、市值的关系。大量筛选时记录所有尝试，重叠收益窗口会影响统计推断。

## 交给选股模型

随候选信号交付公式与版本、股票池、日期与时区、可见时间、价格口径、缺失规则和方向。`factor_report` 使用 `return_close` 或 `close` 构造收益，标签终点须早于截止日。A 股仓新配置默认在信号的下一交易日开盘起算。先统一收益起点再比较两仓的 IC。

在 [A 股多因子仓](https://github.com/PureSaber/a-share-multifactor) 中比较“仅动量”和“动量加负向波动率”。记录入选变化、实际成交、风险与扣费收益。残差 IC 只能帮助选择下一项实验，不能直接换算成账户收益。
