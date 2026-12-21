# 从抓包到检测

本页介绍 2.0 的仿真教学包。3.0 的真实双机实验、讲解与核验请见[讲解手册](../docs/lecture-3.md)。

2.0 随包抓包由 `scripts/generate_demo_pcap.py` 在本机写入文件，包含 117 个模拟报文。修订后的提取器输出 39 条流和 42 个上传字段。CSV 中的标签来自仿真场景。

## Windows 课程模式

在仓库根目录执行 `.\start.ps1 -CourseDemo`。首次安装依赖需要联网。打开「检测与回放」，选择「课程仿真抓包」和「仿真流量决策树」，然后开始批量检测。回放区支持查看真值、预测、分类概率和单条 TreeSHAP 解释，结果可导出 CSV。

以下命令重新从抓包提取字段。输出 CSV 没有标签，适用于步骤演示。随包 `sample_flows.csv` 带标签，可用于展示误判。

```powershell
python scripts/pcap_to_flow_csv.py demo/simulated_capture.pcap -o demo/extracted_flows.csv --summary-json demo/extracted_summary.json
python -m pytest -q tests/test_pcap_to_flow_csv.py
```

## 特征与模型

- 解析器读取传统 libpcap 或增强包 PCAPNG 中的 Ethernet、Raw IPv4 和 Npcap 回环报文，按双向五元组和空闲超时划分流。握手计数要求匹配 SYN、SYN-ACK 和最终 ACK。端口识别、应用层计数与上下文计数采用近似规则，适合小型 IPv4 教学抓包。
- 包速率按包间隔数除以历时计算。零时长流的速率为 0。方向负载由平均包长和该方向包间速率估算。
- 仿真决策树使用独立生成的流特征训练，覆盖 Normal、Reconnaissance、DoS 三类。用于讲解受控场景。训练参数与样本规模见 [仿真模型回执](scenario_model.json)。
- 跨数据对照 LightGBM 只用 UNSW-NB15 官方训练分区中的开发训练记录拟合，从 42 个输入字段中使用 9 个可直接提取的字段。训练与校验信息见 [模型回执](course_model.json)。
- 仿真流量只用于核对检测流程和讨论域偏移。CIC-IDS2017 的公开连接分组五分类成绩见项目的研究证据页。

## 随包抓包实测

同一份 39 条仿真流上，决策树判对 33 条。其中 12 条 Reconnaissance 与 12 条 DoS 均识别，15 条正常流判对 9 条。剩余 6 条正常流被误报为 Reconnaissance。UNSW 对照模型判对 0 条，可用于观察特征和场景变化带来的性能落差。这些数字只描述随包仿真抓包。

在仓库根目录运行 `python -m scripts.build_course_scenario_model` 可重建仿真决策树。若已准备 UNSW-NB15，则可运行 `python -m scripts.build_course_demo_model` 重建跨数据对照模型。

UNSW-NB15 原始特征由 Argus、Bro-IDS 和补充算法提取。[UNSW 官方说明](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
