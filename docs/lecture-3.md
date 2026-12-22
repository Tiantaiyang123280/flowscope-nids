# FlowScope 3.0 使用与复现

## 从一条 TCP 连接开始

下载仓库并解压，双击 [replay.html](flowscope3/replay.html) 即可离线查看双机实验。组员在客户端浏览器发起访问，Codex 协助操作服务端抓包和核验。回放保留帧号、相对时间、TCP 字段和模型结果。原始抓包和请求日志保存在实验设备上。

在「TCP 通信」中选择连接 2（端口 57700 → 18081），依次查看握手、请求与响应、关闭。可对照[五轮汇总](flowscope3/rounds.csv)、[逐连接记录](flowscope3/connections.csv)、[课程报告](flowscope3/report.pdf)和[演示课件](flowscope3/slides.pptx)。

需要分析自己的 PCAP 或 PCAPNG 时，在 Windows 安装 Python 3.12、Node.js 和 npm，在仓库根目录双击 `FlowScope3.cmd`，或在 PowerShell 执行 `.\start.ps1 -Lecture -Port 8766`。首次启动联网安装依赖。在[本机讲解页](http://127.0.0.1:8766/#lecture)选择「导入抓包」，系统将重新解析连接并运行检测模型。可在「案例库」切回内置双机实验。

## 七步演示

| 页面 | 现场操作与观察 |
| --- | --- |
| 01 系统方案 | 从浏览器、无线热点指向服务端。201 个 TCP 帧归为 16 条连接，扣除 1 条就绪连接，五轮实验的 20 次请求形成 15 条正式连接。每条连接生成一行输入。 |
| 02 TCP 通信 | 点击「建立连接」「数据传输」「连接关闭」分段看箭头。点选第 24、25 帧，再用「查看全部 11 帧与原始字段」核对相对序号和原始值。点「返回讲解」回到主线。 |
| 03 HTTP 复用 | 选第 1 轮和「第二次请求」。左侧两次请求分别使用连接 1、2，右侧共用连接 3。点击右侧第 2 次请求，在第 35 和 40 帧之间找不到新握手，第二次请求沿用序号 373。返回讲解，主案例仍是连接 2。 |
| 04 特征提取 | 依次点「连接时长」「正向包数」「反向包数」，点击帧号核对原始记录。第 31 帧减第 21 帧的时间为 19.6608 毫秒。按首帧方向计数，客户端 5 包、服务端 6 包，纯确认也计入包数。模型读入 `dur = 0.0196608` 秒、`spkts = 5`、`dpkts = 6`。 |
| 05 特征验证 | 固定随机森林和同一批 15,907 条 TCP 验证记录。仅用总包数、区分双向包数、再加时长，Macro-F1 分别为 0.7999、0.8723、0.8927。连接 1、2 同样是 5 发 6 收，却分别持续 97.72 和 19.66 毫秒。 |
| 06 模型选择 | 固定这三个输入，比较逻辑回归、决策树和随机森林。随机森林验证得分最高，取 64 棵树的类别分数均值做判断。地址、端口与实验编号只用于核对。 |
| 07 实测结果 | 右侧连接 2 判为正常，与实验记录 1A2 一致。15 条已知正常连接中 12 条判对、3 条误报，双机实验误报率 20%。左侧另列 UNSW-NB15 官方测试分区 43,095 条 TCP 记录的二分类结果，Macro-F1 为 0.7188，攻击召回率 98.24%，攻击精确率 55.84%。点击「导出证据」保存 JSON。 |

**TCP 页值得停留的三个位置**

- 第 21 至 23 帧。两端的初始序号分别显示为相对值 0。SYN 占用一个序号，所以客户端发送第三次握手时，Seq 和 Ack 都是 1。
- 第 24 至 27 帧。请求从序号 1 开始，占用 372 字节。下一帧的 Ack 为 373，指向下一个期待的字节。响应头占 253 字节，正文分为 1,460 和 140 字节两段。同一条 HTTP 响应可以跨越多个 TCP 段。
- 第 28 至 31 帧。服务端先发送 FIN，客户端确认到 1855。客户端再发 FIN，服务端确认到 374。FIN 占用一个序号，纯 ACK 不占。抓包中最后可见的报文只能确定观测终点。

这批双机请求全部是正常访问，可以检查误报。攻击召回率来自有攻击标签的公开测试记录。对其他导入文件，若实测页显示「实际类别待核查」，请保留这一状态，另找对应日志核实。

## 在本机运行测试并训练模型

启动完整版后，在仓库根目录另开 PowerShell 窗口。若使用已有 Python 环境，将 `$python` 换成对应的解释器路径。仅原实验的重导入测试需要通过环境变量 `FLOWSCOPE_CLASS_PCAP` 指定原始抓包，缺省时跳过该项。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pytest -q tests/test_lecture.py
```

[数据清单](flowscope3/sources.json)列出了 UNSW-NB15 的来源、校验值、训练与测试分区。首次复现执行下载和预处理，已有完整数据可直接运行训练脚本。

```powershell
& $python -m flowscope.data download
& $python -m flowscope.data prepare
$run = Join-Path 'output' ('tcp-check-' + [guid]::NewGuid().ToString('N'))
& $python scripts/train_tcp_course.py data/processed/unsw-nb15 --out "$run/model" --archive "$run/results"
```

用 64,039 条 TCP 记录训练，15,907 条记录验证。确定模型后，用官方训练分区全部 79,946 条 TCP 记录重新拟合。可将新生成的 `model/tcp-detector.json` 与 [仓库中的模型记录](../demo/tcp-detector.json) 对照。逐条预测见输出目录的 `results/validation.csv` 与 `results/test.csv`。

## 输入边界

支持传统 PCAP 和 PCAPNG 增强包，主要覆盖 Ethernet、Raw IPv4、Npcap 回环的 IPv4/TCP。上限 12 MiB、12000 帧、300 条连接。当前不做 TLS 解密、IPv6、IP 分片重组或任意 HTTP 分块编码。超出范围请用 Wireshark 核对。只有带下述实验轮次标记且有完整证据的文件自动配对，其余可按连接逐帧查看。

## 重新采集双机实验

两台自有或获授权的电脑接入同一局域网。服务端运行 Python，客户端使用浏览器。下列两种采集方式任选一种。示例中的接口和地址按本机配置替换。

### 服务准备
在服务端根目录用终端查看 WLAN 的本机 IPv4 和前缀。将下例地址替换为实际值，不需要开放 FlowScope 后台。

```powershell
Get-NetIPAddress -InterfaceAlias WLAN -AddressFamily IPv4
& $python scripts/lan_classroom.py 192.168.1.20/24
```

把打印的临时网址仅交给另一台电脑。对方打开后点击“开始双机实验”，不要提前关闭页面。终端同时打印本次目录，里面的 peer.txt 表示客户端已准备好。服务端只响应固定实验资源，总时限为启动后 30 分钟，成功完成后约 6 秒自动退出。不要把临时网址放进公开仓库。若不通，先检查两机是否在同一网段、热点是否允许互访。不要关闭系统防火墙。

### 方式一　组员手动采集
在 Wireshark 选择正确的 WLAN 网卡，设置捕获过滤器 `tcp port 18081 and host 客户端IPv4 and host 服务端IPv4`，用实际地址替换两个占位项。组员亲手点击开始后，在第二个终端执行以下命令。实验已开始时不要重复触发。

```powershell
$lab = '填入本次打印的目录'
New-Item -ItemType File -Path "$lab/capture.ready"
```

看到客户端显示完成后稍等几秒，让关闭报文到齐。组员在 Wireshark 停止，将文件保存为该目录中的 pair.pcapng。记录操作者、日期、接口、条件及任何异常。正式导入前对比日志中的 20 个实验事件。若额外捕获了就绪轮询，可保留全部流，按请求标记识别正式连接。

### 方式二　一次性调用采集工具
已有 Wireshark 和 Npcap 时，可以用其界面中确认的接口名，在第二个终端执行下例。选择正确接口，只采集与所选同伴之间的实验流量。不会按组重复启动抓包，也不会自动重试。若本机 Npcap 限定管理员访问，启动采集时可能出现一次系统授权，取消后停止。

```powershell
$lab = '填入本次打印的目录'
& $python scripts/capture_lesson.py $lab 192.168.1.20/24 WLAN --dumpcap dumpcap.exe
```

接口名以本机实际 Wireshark 捕获设备标识为准，可将 WLAN 换成对应的 NPF 设备名。采集窗口约 35 秒，等待程序退出并写完文件再导入。每轮两组交替执行。请求最后一段例如 1B2 表示第一轮复用组第二次请求。文件只保留本机，公开时应移除网络地址、设备描述与原始载荷。

### 用 TShark 和服务日志交叉核验

在本次实验目录中保留 `pair.pcapng` 和 `requests.jsonl`。将 TShark 加入 PATH 后执行下列命令，或将 `tshark.exe` 改为安装路径。

```powershell
& $python scripts/verify_lecture.py $lab --tshark tshark.exe --save "$lab/checked.json"
```

核验脚本按端口 18081、五轮配对实验和指定的 HTTP 请求格式，检查流号、帧号、相对时间、序号、确认号以及服务端日志。新采集的临时端口、帧号与时长可能变化。公开案例的第 35、40 帧对应同一条连接中的两次 GET，复现实验时按轮次和请求标记定位。

### 单机备用
在 Wireshark 选择 Npcap Loopback Adapter，过滤本机回环的实验端口。开始一次连续采集后运行 `& $python scripts/http_lab.py loopback --rounds 5`，结束后停止，另存到单独目录。脚本仅发起真实 HTTP 请求，不申请抓包权限，回环使用固定路径，按日志端口逐条检查，不计入双机配对统计。

## 数据保护与局限
后台监听 127.0.0.1。导入时不保存原始载荷，记录会写入本机 runtime/lecture 与 runtime/flowscope.sqlite，文件名、端口、时间和序号仍可关联到通信，分享前须审查。原始 PCAPNG、实验日志、临时页面地址和含身份的课程材料不纳入源码压缩包。使用仿真数据测试异常文件时应标注测试用途。
