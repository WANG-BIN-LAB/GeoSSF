# GeoSSF 数据与评估划分

本项目包含 CATH 4.2 划分清单。原始结构、处理后的缓存、模型权重和 TS50、TS500 数据需另行获取。正文中的输入包含骨架与天然侧链几何信息，分子表面来自天然原子结构。

## CATH 4.2 清单

[spilit.json](../dataset/spilit.json) 沿用原项目的文件名，记录训练集 18,024 条、验证集 608 条、测试集 1,120 条。域 ID 包含链标识，例如 `3fkf.A`。

[正文测试子集](../dataset/cath_test_subsets.json) 记录 Short 和 Single 的完整 ID。两份名单取自归档的 CATH 评估报告，冻结基线及 GeoSSF 三个种子（6666、2026、1）记录的成员一致。All 对应 `spilit.json` 中的 `test`。

| 正文分组 | 蛋白质条目数 | 评估残基数 | 成员依据 |
|---|---:|---:|---|
| All | 1,120 | 181,681 | `test` |
| Short | 94 | 7,053 | `short` |
| Single | 103 | 11,800 | `single` |

Short 和 Single 都属于 All，且有 40 个共同 ID。脚本按 ID 匹配缓存中的条目，保留缓存顺序。若测试缓存有重复、缺失或清单外 ID，默认评估会报错，避免在不同样本上报告同名结果。

## 缓存文件

`--data` 指向数据根目录。按 [数据加载器](../dataset/CATHdataset.py) 的 `processed_file_names` 规则，两个入口使用以下路径。

```text
CATH4.2/
└── processed/
    ├── train/CATH_4_2.pt
    ├── validation/CATH_4_2.pt
    └── test/CATH_4_2_all.pt
```

训练和验证使用前两项。最终评估和独立评估均以 `task="all"` 读取第三项，再从中选取两个子集。现有入口不单独读取 Short 或 Single 缓存。`--skip-test` 跳过训练结束时的测试。

如从原始结构开始，加载器会遍历数据根目录下的 `train/`、`validation/`、`test/`，以去掉 `.pdb` 后缀的文件名作为 ID。加载器不会自动按 `spilit.json` 分配文件。原始处理逻辑还会读取 `processed/<split>/find_second.txt`。项目未附这些辅助文件，无法仅凭划分清单完成原始数据处理。

## 兼容旧版报告

默认命令见 [训练](../README.md#training) 和 [评估](../README.md#evaluation)。按正文统计时省略 `--chain-set`。

显式传入 `--chain-set` 会启用旧版筛选并发出提示。旧版依据外部 JSONL 的 `name`、`seq` 和 `num_chains` 字段，以序列长度 ≤ 100 和链数为 1 分别筛选两组。两种模式保留相同的输出键。比较结果时请核对参数和每组的 `n`，避免混用两种划分。

恢复率 `token_acc` 按残基汇总，单位为百分比。困惑度 `ppl` 先在每条蛋白质内计算平均负对数似然，再对蛋白质等权求均值，最后取指数。正文表 3 的 GeoSSF 数值为三个种子的均值与样本标准差。
