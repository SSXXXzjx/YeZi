# 叶子 · YeZi

Linux 终端里的本地图片标注工具。支持两张图试跑、断点续跑和数据集 ZIP 导出。

![叶子启动界面](docs/terminal.png)

## 快速开始

使用 Python 3.11 或更新版本。打标签会使用当前环境的 PyTorch 和 torchvision。

```bash
git clone https://github.com/SSXXXzjx/YeZi.git
cd YeZi
pip install -r requirements.txt
yezi
```

从改名前的版本升级时，先更新源码，再用同一个 `pip` 执行一次 `pip uninstall -y lizi`，然后按上面的方式安装。

进入叶子后，输入 `/run /图片目录` 开始。所选模型缺失时，叶子会询问是否下载。

用 `/model` 在默认 8B 与官方 Qwen3-VL-4B 之间选择。选中后，可设置本地目录，也可选「自动下载」立即下载并启用。已有模型也可用 `/model /模型目录` 或环境变量 `YEZI_MODEL_PATH` 指定。

| 命令 | 用途 |
| --- | --- |
| `/run` | 开始打标签 |
| `/model` · `/prompt` · `/output` | 设置模型、提示词和输出目录 |
| `/preview` · `/format` | 设置试跑和标签格式 |
| `/zip` | 设置 ZIP，默认开启 |
| `/tools` · `/resume` | 批量重命名、缩放或继续任务 |
| `/clear` | 清屏并回到首页 |
| `/help` | 查看全部命令 |

用 ↑↓ 选择菜单项，按 Enter 确认，按 Esc 返回。输入 `/` 或 `\` 补全命令。标签默认写到图片目录下的 `tags/`，全部成功后生成 `dataset.zip`。
