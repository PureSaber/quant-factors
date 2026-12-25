# quant-factors

给定同一交易日的一组证券，哪些特征能帮助区分它们之后的表现？本库计算因子，检查数据覆盖、预测期和信号之间的重复信息。输出是因子表与筛选报告。选股、持仓和交易成本由下游策略处理。

[查因子](docs/COMPLETE_CATALOG.md) · [动量与低波动实验](docs/momentum-low-volatility.md) · [筛选与自定义公式](docs/research-screening.md) · [接口与维护](docs/interfaces-and-maintenance.md)

## 第一次运行

从仓库根目录开始，使用已激活的独立 Python 环境。项目要求 Python 3.10 及以上，建议用 3.12。安装需要访问依赖源和锁定的 Git 仓库。

~~~sh
python -m pip install --no-deps -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
~~~

下面两步可以离线运行。输出写入本仓的 `data/`，重复执行会覆盖同名示例结果。

~~~sh
python -m quant_factors.cli compute --input tests/fixtures/prices.csv --factors momentum_20d,mean_reversion_z_20d --output data/factors.csv
python -m quant_factors.cli screen --config configs/screening.yaml
~~~

| 打开文件 | 应当看到什么 | 说明 |
|---|---|---|
| `data/factors.csv` | 22 行，动量有 2 个有效值，均值回归有 3 个 | 单只证券的计算示例。20 日涨幅需要 21 个收盘价 |
| `data/factor-report.json` | `coverage` 中 15 行、12 行有效、覆盖率 0.8 | 筛选读取[另一份面板](configs/panel.csv)，三只证券各有五天数据，计算单日变化 |

第二步的输入由[筛选配置](configs/screening.yaml)指定。找不到文件时先检查工作目录。想看多个预测期和因子增量信息，可运行[八只合成证券的对照实验](docs/momentum-low-volatility.md)。

## 选用哪个入口

| 目标 | 命令或接口 | 可用范围 |
|---|---|---|
| 查全量目录 | `quant-factors list --all --json` | 查看 `counts`、`interfaces`、字段、预热期和时点要求 |
| 查核心因子 | `quant-factors list --json` | 与 `core.list_factors()` 对应，供 `compute_factors` 和 Studio Notebook 使用 |
| 计算日频研究因子 | `quant-factors compute --factors …` 或 `compute_research_factors` | 按名称和表达式计算，显式指定所需因子 |
| 汇总分钟数据 | `quant_factors.research_factors.compute_minute_factors` | 输入按证券、日期、日内时间排好序的行情 |
| 检查因子组合 | `quant-factors screen` 或 `factor_report` | 覆盖率、分期 Rank IC、因子相关性、残差和中性化对照 |
| 生成认证因子表 | [FactorFrame](docs/interfaces-and-maintenance.md) | 使用已验证输入、明确的频率和时点 |

以 [118ce22](https://github.com/PureSaber/quant-factors/commit/118ce22e7be11a3af8a1ffb7f301cd238d904761) 为例，完整目录去重后有 **673 个名称**，其中 664 个支持日频面板，9 个使用分钟数据。核心表有 53 项，`compute_factors` 在未指定因子时使用其中 17 项。不同窗口和相近公式可以各占一个名称。

## 如何判断候选因子值得继续研究

1. **核对定义。** 从[常用公式](docs/FACTOR_CATALOG.md)查单位、窗口与方向。例如旧版 `turnover_20d` 是平均成交量，真实换手率另见 `turnover_rate_20d_v2`。
2. **检查样本。** 按日期检查缺失、预热和当时可见的财报。筛选只使用收益终点严格早于截止日的标签。
3. **比较新信息。** 检查候选信号能否在现有因子之外改善排序，并比较各年份的稳定性。用[滚动验证与多重检验](src/quant_factors/validation.py) 复核批量筛选结果。
4. **交给策略。** 带上公式版本、时间口径、方向和缺失规则，在下游按同一股票池与费用回放。例如 [A 股多因子选股](https://github.com/PureSaber/a-share-multifactor) 的传统配置使用核心表及A 股仓的特有输入，完整目录中可计算的名称还要经过下游校验。

## 更多资料

[财务字段](docs/FINANCIAL_FOUNDATIONS.md) · [持久缓存](docs/persistent-cache.md) · [维护指引](AGENTS.md) · [MIT 许可证](LICENSE)

本版 quant-data-kit 固定提交为 `a84c7306a2f3ad6d2f2c90901d6525d091ab49d6`。复现时对照 [pyproject.toml](pyproject.toml) 和 [requirements.lock](requirements.lock)。
