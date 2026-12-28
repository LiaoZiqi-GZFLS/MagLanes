# MagLanes 中文快速入门

[English](README.md) · [物理模型和数值约定](BACKEND.md) · [MIT 许可](LICENSE) · [引用信息](CITATION.cff)

MagLanes 用于批量模拟单层磁性薄膜和圆盘的随机磁化动力学。每条轨迹都有自己的时间步长、观测时刻和热噪声序列。重新排列任务或单独重放某一次试验时，可以保留原先分配的随机流。

当前开发版使用固定步长 Heun 积分、开放边界和单层网格。程序自带求解器，通过 JSON 定义实验，可读写部分 OVF 文件。安装和运行均不需要 MuMax3。程序不解析 `.mx3` 脚本。

## 安装和自检

建议在新建的 Python 3.10 或更高版本环境中执行下列命令。CPU 自检会运行两个短算例，比较 24 个阶段终点的磁化均值，默认绝对容差为 2×10⁻⁶。

~~~sh
git clone https://github.com/LiaoZiqi-GZFLS/MagLanes.git
cd MagLanes
python -m pip install ".[physics]"
python -I -m maglanes self-check
~~~

自检输出应包含 `"status": "ok"`。如果只想查看任务如何排队，可以仅安装基础包，运行下面的命令。

~~~sh
python -m pip install .
python -I -m maglanes plan examples/streams.json --width 2
~~~

## 第一个薄膜实验

在空目录中导出示例、查看任务、运行 CPU 求解器，然后验证输出。

~~~sh
python -I -m maglanes example film.json
python -I -m maglanes plan film.json --film --width 2 --write streams.csv
python -I -m maglanes run film.json results-film --width 2 --device cpu
python -I -m maglanes analyze results-film
~~~

每次运行请使用新的输出目录。`streams.csv` 保存随机流和观测计划，`endpoints.csv` 保存各阶段的读数，`run.json` 保存运行信息及校验值。示例只有 160 fs，适合检查流程，不能据此判断热平衡或估算器件的翻转概率。

## 根据研究问题选择接口

| 目标 | 操作与说明 |
|---|---|
| 查看圆盘边界、驱动和读出定义 | 运行 `python -I -m maglanes example --disk disk.json`，然后按薄膜示例运行。圆盘外的真空格不计入磁化均值。 |
| 在 GPU 上批量运行多种时间步长 | 按设备安装 [CUDA 版 PyTorch](https://pytorch.org/get-started/locally/)，再在仓库目录执行 `python -m pip install ".[cuda]"`。按[批量实验](ENSEMBLES.md)先检查计划。 |
| 判断撤流后是否仍保持翻转 | 参考[长脉冲实验](PULSES.md)，分别分析撤流和弛豫后的终点。 |
| 比较不同实现的数值误差 | 参考[共同热场](COMMON_FIELDS.md)，给两个实现输入同一组以特斯拉为单位的热场。 |

按原来的标识重放同一条轨迹不会增加独立样本数。进行定量研究时，请同时检查时间步长、网格分辨率和采样误差，保留原始输入、版本号及运行记录。

## 许可和引用

项目采用 [MIT 许可](LICENSE)，[NOTICE.md](NOTICE.md) 列出沿用的代码、保留的署名及科学参考资料。论文中可使用 [CITATION.cff](CITATION.cff) 引用软件并注明所用版本或提交哈希。
