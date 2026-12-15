# quant-factors

Shared factor computation library.

## Commands

```bash
pip install -e ".[dev]"
quant-factors list
quant-factors screen --config configs/screening.yaml
pytest -q
ruff check src tests
```

## 从计算核对到筛选

- 按 README 的锁定安装复现，开发安装另见上方。用 quant-factors list --all --json 区分完整目录与默认列表。保留历史默认值和输出列。
- 同步检查 configs/expressions.yaml 与 configs/screening.yaml 的公式。以固定截止日核对预热、缺失和标签终点，标签终点须严格早于截止日期。
- 修改研究接口后运行 python -m pytest -q tests/test_research.py tests/test_expressions.py tests/test_catalog.py，另验 Studio Notebook 调用的 compute_factors。
