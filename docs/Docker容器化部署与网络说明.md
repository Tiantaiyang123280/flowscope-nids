# Docker 容器化部署与网络说明

镜像分两阶段构建。Node/TypeScript 产出 React 静态页面，Python 运行 FastAPI 并提供前端页面与 API。应用在容器内监听 `0.0.0.0:8000`。Compose 把容器端口映射到宿主机的 `127.0.0.1:8000`。

## 启动课程演示

在仓库根目录执行下列命令。首次镜像构建下载基础镜像与依赖，课程样本和权重随镜像提供。

```bash
docker compose up --build -d
docker compose exec flowscope python -m flowscope.course_demo
curl http://127.0.0.1:8000/api/health
```

打开 `http://127.0.0.1:8000`，在「检测与回放」选择课程样本和模型。重跑初始化会刷新同一份示例记录。容器日志可用 `docker compose logs flowscope` 查看。

## 网络和数据路径

- 浏览器向本机端口建立 HTTP 连接，经由 Compose 映射访问容器服务。前端与 API 共用入口。
- 上传接口接收 CSV 或 Parquet，按块落盘和检查 42 个输入字段。推理输出保存为 Parquet，页面按批读取结果。
- `data/`、`artifacts/`、`runtime/`、`research/` 和 `output/` 挂载到宿主机，用于保留数据、模型和实验记录。

仓库提供面向受控访问的 [Nginx 模板](../deploy/nginx.conf.example)。使用前填写域名和 HTTPS 证书路径，生成 `auth_basic_user_file` 指定的口令文件。课程演示可以直接使用回环地址。
