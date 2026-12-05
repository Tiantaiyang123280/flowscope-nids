# FlowScope 课程升级补丁 v2

补丁基于公开仓库 `Tiantaiyang123280/flowscope-nids` 的 `a7fbd51546f53dc6e27d23ed1853921573e102d6`。将压缩包内的目录和文件覆盖到该版本的仓库根目录。课程样本、教学与跨数据对照权重及回执位于 `demo/`。

Windows 上使用 PowerShell 启动。首次安装 Python 和前端依赖需要联网。依赖就绪后，课程模式直接使用随包数据和模型。

```powershell
.\start.ps1 -CourseDemo
```

打开「检测与回放」，选择「课程仿真抓包」与「仿真流量决策树」，运行检测。可另行上传 `demo/sample_flows.csv` 验证上传接口与导出。

- [演示步骤与范围](demo/README.md)
- [容器部署说明](docs/Docker容器化部署与网络说明.md)
- [计网视角与答辩提纲](docs/计网视角分析与课程演示指南.md)
