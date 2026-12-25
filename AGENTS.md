# quant-factors

Shared factor computation library.

## Commands

```bash
python -m pip install --no-deps -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
quant-factors list
quant-factors screen --config configs/screening.yaml
pytest -q
ruff check src tests
```

## 从计算核对到筛选

- 按 README 的锁定安装复现，开发安装另见上方。用 quant-factors list --all --json 区分完整目录与核心表。保留历史默认值和输出列。
- 同步检查 configs/expressions.yaml 与 configs/screening.yaml 的公式。以固定截止日核对预热、缺失和标签终点，标签终点须严格早于截止日期。
- 修改研究接口后运行 python -m pytest -q tests/test_research.py tests/test_expressions.py tests/test_catalog.py，另验 Studio Notebook 调用的 compute_factors。

## 文档维护

联合工作区的写作约定见相邻仓库 `quant-research-notes/DOCUMENTATION.md`。本仓 README 负责首次使用，详细规则放入 docs/。调整默认值、数据要求或输出时，同步核对样例、相对链接和预期输出。研究记录区分模拟输入、历史复核和未来观察。
