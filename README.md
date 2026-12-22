# FlowScope 网络入侵检测系统

FlowScope 从一条 TCP 连接出发，展示原始报文如何转化为模型输入。用浏览器连续请求两次相同的内容，分别新建连接与复用连接，检测系统会得到几条记录？

**[在线交互演示](https://tiantaiyang123280.github.io/flowscope-nids/)** · [下载离线交互演示](https://raw.githubusercontent.com/Tiantaiyang123280/flowscope-nids/main/docs/flowscope3/replay.html) · [实验报告](docs/flowscope3/report.pdf) · [演示课件](docs/flowscope3/slides.pptx) · [运行与复现实验](docs/lecture-3.md)

![连接 2 的 GET 请求和 HTTP 响应](docs/flowscope3/tcp.png)

## FlowScope 3.0 双机实验

打开[在线交互演示](https://tiantaiyang123280.github.io/flowscope-nids/)即可回放五轮双机实抓数据，无需安装软件。离线使用时，下载仓库并打开 `docs/flowscope3/replay.html`。切换到「TCP 通信」的「数据传输」，选择第 24 和 25 帧，观察为什么一个 372 字节的 GET 请求会得到确认号 373。

两台电脑接入同一无线热点。服务端共捕获 201 个 TCP 帧，除去一次就绪检查，20 次请求共用 15 条连接。短连接组每次建连，复用组每轮将两次请求放到同一条连接中。[五轮耗时](docs/flowscope3/rounds.csv)和[逐连接分类结果](docs/flowscope3/connections.csv)可逐项核对。

| 任务 | 数据与结果 |
| --- | --- |
| 提取特征 | 连接 2 持续 19.6608 毫秒，客户端 5 包，服务端 6 包 |
| 选择模型 | 用相同的 15,907 条 TCP 验证记录比较逻辑回归、决策树和随机森林 |
| 测试模型 | UNSW-NB15 官方测试分区中的 43,095 条 TCP 记录，正常和攻击二分类 Macro-F1 为 0.7188，攻击召回率 98.24%，攻击精确率 55.84% |
| 核对双机实测 | 15 条正式连接均为正常访问，模型判对 12 条，误报 3 条，双机实验误报率 20% |

双击根目录的 `FlowScope3.cmd`，或运行 `.\start.ps1 -Lecture -Port 8766`，即可在[本机平台](http://127.0.0.1:8766/#lecture)导入自己的 PCAP 或 PCAPNG 文件，重新计算特征并执行随机森林推理。首次启动需要 Python 3.12、Node.js 和 npm。

## 其他研究实验

研究平台以 React、TypeScript 和 ECharts 展示结果，FastAPI 处理批量推理与实验查询。平台支持 CSV 与 Parquet 流量特征文件，可比较模型、分析误报和漏报并导出逐样本结果。下列 CIC-IDS2017 五分类实验与上述 TCP 二分类分别评估。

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
