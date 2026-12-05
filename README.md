# FlowScope 网络入侵检测研究平台

FlowScope 是本机运行的流量检测与可视化平台。它使用 React、TypeScript 和 ECharts 展示结果，FastAPI 处理批量推理与实验查询。平台支持 CSV 与 Parquet 流量特征文件，可回放检测结果、比较模型、查看误报与漏报并导出逐样本结果。

## 已核验的公开基准

在修正 CIC-IDS2017 的公开连接分组五分类协议下，十组测试的平均 **Macro-F1 为 0.90376**，公开对照为 **0.90002**。十个测试划分与作者锁定的实现逐行一致。按划分配对的 95% 区间为 **-0.00758 至 +0.01425**，跨过零。

- [公开论文与协议](https://www.mdpi.com/2079-9292/15/18/4074)
- [逐划分得分及核验证据](research/published/cic2017-conn5tuple.json)
- [五分类复现手册](docs/CIC2017公开连接分组五分类复现.md)

## Windows 本机运行

安装 Python 3.12、Node.js 和 npm，在 PowerShell 执行。

```powershell
.\start.ps1
```

平台默认绑定 [127.0.0.1:8000](http://127.0.0.1:8000/)。首次启动安装依赖、下载并整理公开的 UNSW-NB15 数据。训练本机可选模型需运行以下命令。

```powershell
.\.venv\Scripts\python.exe -m flowscope.experiments train --model lightgbm --seed 42
```

运行完整测试前需准备可选的重采样依赖。

```powershell
.\.venv\Scripts\python.exe scripts/setup_resampling_optional.py
.\.venv\Scripts\python.exe -m pytest -q
```

五分类复现从[公开数据清单](research/published/benchmark-sources.json)下载校验后的数据和作者源码，在本机生成模型和逐样本预测。Git 仓库包含项目源码、聚合指标和文档。

## 课程演示与容器部署

Windows 上可执行 `.\start.ps1 -CourseDemo`。该入口使用随包的仿真样本、教学模型和本机依赖，跳过公开数据集下载。首次安装依赖仍需联网。

- [抓包转换、推理、回放与导出](demo/README.md)
- [Docker 启动与容器网络](docs/Docker容器化部署与网络说明.md)
- [计算机网络与答辩提纲](docs/计网视角分析与课程演示指南.md)
