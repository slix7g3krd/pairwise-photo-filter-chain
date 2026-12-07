# pairwise-photo-filter-chain

## 领域

应用开发

## 主题

相册滤镜链与撤销

## 说明

撤销按层级、预览按同管线、导出按原尺寸。

## 目录

- `mobile/__init__.py`
- `mobile/filterchain.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_filterchain.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
