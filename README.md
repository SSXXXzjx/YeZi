# 叶子 · YeZi

在 Linux NVIDIA 实例上下载 GGUF、按显卡架构编译 llama.cpp、启动模型并查看每次请求的 token 用量。启动命令是 `yezi`。已有模型可直接使用，下载和启动分别确认。

![叶子启动页，头顶小芽的小猫说「喵，你来啦！」](docs/terminal.png)

## 安装

适用于挂载了 `/hy-tmp` 的恒源云 Linux 实例。请使用 Python 3.11 或更高版本，先用 `nvidia-smi` 和 `nvcc --version` 确认驱动及 CUDA 工具链可用。叶子复用当前 Python 环境，无需安装 PyTorch。

```bash
cd /hy-tmp
git clone https://github.com/SSXXXzjx/YeZi.git
cd YeZi
python -m pip install -r requirements.txt
yezi
```

也可以上传 ZIP，解压后进入含 `pyproject.toml` 的目录执行最后两行。升级旧版时使用新目录，避免混入旧文件。安装采用可编辑模式，请保留项目目录。通过 Git 安装的用户可在项目目录执行 `git pull --ff-only`，再运行安装命令。

## 从下载到聊天

1. 输入 `/hf`，用 ↑↓ 选择仓库。也可以直接输入 `/hf qwen4`、`/hf muse` 或粘贴 Hugging Face 模型链接。已有 GGUF 时直接到第 3 步。
2. 所有文件初始均未勾选。用 ↑↓ 移动，空格勾选或取消，选好后按 Enter 确认，Esc 返回。默认保存到 `/hy-tmp/仓库名`，可改上级路径和子文件夹。核对文件及总大小后开始下载。中断后重新选择相同文件和目录即可复用缓存。
3. 输入 `/server`，选择「选择 GGUF 并启动」。确认搜索路径，选择主模型和同目录的视觉投影。只聊天可选「仅文本」。核对模型 ID 和上下文后确认启动。
4. 等待面板就绪，检查**实际上下文**。Ctrl+C 返回菜单，服务继续在后台运行。用 `/status` 重新打开面板，或在 `/server` 选「停止当前服务」并确认后换模型。
5. 在 `/server` 查看 API Key 和接入地址，按下面的 SSH 说明连接本地客户端。

## 默认仓库

| 入口 | 仓库 | 主模型 | 图文模式另选 |
| --- | --- | --- | --- |
| `/hf muse` | [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | Q4_K_M 或 Q8_0，任选其一 | `mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` |
| `/hf qwen4` | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | 任选一种量化，手动勾选两片 | `mmproj-Qwen4-35B-A3B-BF16.gguf` |

其他仓库用 `/hf 作者/仓库名`。默认通过 `https://hf-mirror.com` 匿名读取公开仓库，启动叶子前执行 `export HF_ENDPOINT=https://huggingface.co` 可切换官方源。粘贴文件直链只会将光标定位到对应文件。下载分片时请确认同一量化的所有分片均已选中。

### 仓库清单遇到 HTTP 429

叶子在当前会话中缓存成功读取的文件清单 5 分钟。遇到 API 限流时，Muse 和 Qwen4 的默认分支可使用随安装包提供的清单，仍由你手动勾选文件。页面会提示清单版本和剩余等待时间。下载时使用该版本，刚发布的文件可能还没收录，等待结束后重新进入仓库即可刷新。

同一个源的仓库共用限流等待时间。其他仓库或指定版本缺少备用清单时，叶子会按照服务端提示等待并重试一次，按 Ctrl+C 可取消。等待超过 5 分钟或重试后仍被限流时，请稍后再试。文件下载仍需网络，下载阶段若被限流，可在服务端提示的时间后重选相同文件和目录。

### Qwen4 · 48 GB 显存和 62 GB 内存

建议先用仓库根目录下这两个文件。总计约 38.58 GB，图文模式另需约 0.90 GB 的 BF16 投影。文件大小仅代表磁盘占用。第二片包含 PLE 数据，两个文件放在同一目录，启动时只打开第一片。请保留原文件名。无需额外下载 LoRA，叶子不会自动挂载适配器。

```text
Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf
Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf
```

[Qwen 原模型说明](https://huggingface.co/Qwen/Qwen4-35B-A3B)给出的原生上下文是 **1,048,576 tokens**。叶子为 AD-Q4_K_M 启用思考，使用原模型推荐的思考采样参数。以下是服务端关键选项，已自动传入。

```text
-c 1048576 -np 1 --jinja --reasoning on
--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1
--fit on -fa on -ctk q8_0 -ctv q8_0 -b 512 -ub 128 --load-mode mmap --lazy-mode on
```

第三行是叶子为单卡长上下文选择的运行参数。按需读取大表，显存不足时允许部分层使用 CPU。实际内存还受 KV 缓存、索引、视觉投影和运行缓冲区影响。服务能分配窗口不保证能在给定硬件上处理满窗口。输入、思考和回复共享窗口，客户端可覆盖采样参数或设置更小的输出限制。

[AtomicChat 模型卡](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)单独列出 AD-IQ4_XS 1.8 长上下文预设。对于 AD-IQ4_XS 文件，叶子采用该组采样值和高推理强度，默认输出预算为 1,024 tokens。此限制不用于 AD-Q4_K_M。其他 Qwen4 本仓库根目录量化沿用原模型思考采样。

### Muse 与其他模型

Muse 使用 1,048,576 上下文、单会话、Q8_0 KV 和原有采样配置。用 `/muse` 查看[安装、启停、密钥和 DeepSeek Harness 命令](yezi/Muse-恒源云常用命令.txt)。Muse 图文模式自动自检 WebP，动图仅读首帧。可在项目目录执行 `python check_muse_images.py` 检查 JPEG、PNG 和 WebP，或用 `YEZI_WEBP=0 yezi` 重新启动服务以关闭兼容处理。其他未匹配的 GGUF 使用自动上下文和默认采样。

## 从本地连接

新版叶子使用当前运行的主模型文件名作为 `/v1/models` 返回的模型 ID。保留大小写、量化、分片编号和扩展名，省略目录。英文逗号在 llama.cpp 中用来分隔别名，叶子会把文件名里的英文逗号换成下划线。分片模型以第一片命名。

- `Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf`
- `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf`

升级后重新进入叶子，用 `/server` 停止旧服务，再启动所选模型。等服务就绪后，在 DeepSeek Harness 的提供商设置中点「获取可用模型」，勾选完整文件名，更新列表并保存。新建会话选择新 ID。单模型服务只返回当前加载的模型。

服务监听 `0.0.0.0:8080`，建议关闭公网端口映射，使用 SSH 转发。将云控制台的 SSH 登录命令粘贴到**叶子提示符**。以下仅为格式示例。

```text
ssh -p 2222 root@gpu.example.com
```

复制生成的整行命令到本地 PowerShell 执行并保持窗口开启。以后在叶子输入 `ssh`，或在云端 Bash 执行 `yezi ssh` 可复用登录地址。切换实例后重新粘贴。叶子只保存用户名、主机和端口到 `~/.config/yezi/ssh-login.txt`。

- 本地检查用 `curl.exe --noproxy "*" http://127.0.0.1:8080/health`，就绪时返回 `{"status":"ok"}`。
- DeepSeek Harness 等兼容客户端填写 `http://127.0.0.1:8080/v1`，模型 ID 与面板一致。API Key 从 `/server` 获取，两个模型共用实例上的 `/hy-tmp/muse-api.key`。请勿公开密钥。
- 要核实服务实际分配的上下文，在云端 Bash 运行以下命令，检查 `meta.n_ctx`。训练上限显示在 `meta.n_ctx_train`。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer $(head -n 1 /hy-tmp/muse-api.key)" | python -m json.tool
```

## 运行维护

| 命令 | 功能 |
| --- | --- |
| `/llama` | 单独检查 CUDA 架构并编译 llama.cpp，完成后不启动 |
| `/server` | 选择模型、启动、查看密钥、生成隧道命令或停服 |
| `/status` | 查看加载状态、上下文、显存、GPU、CPU、内存和每次请求的 token 用量 |
| `/help` · `/clear` · `/exit` | 命令列表、清屏和退出叶子 |

首次启动会检查计算能力和已有构建，必要时重新编译。缺少系统工具时可能需要 root 权限和可用的 apt 软件源。若 GitHub 下载超时，可将 [llama.cpp 源码包](https://github.com/ggml-org/llama.cpp/archive/af0cdb0a1e502a5610e4d44cb2047d27208f8c60.zip) 上传到 `/hy-tmp` 并保留原文件名。

每次启动重新计数，统计写入 `/hy-tmp/.yezi-events.log`，服务记录写入 `/hy-tmp/.yezi-server.json`，两者不保存对话正文。只能通过叶子停止本工具启动的服务。退出叶子或停止模型后，云实例仍可能计费。

在项目目录运行 `python -m unittest discover -s tests` 进行本地测试。实际的 CUDA 编译、显存占用和百万上下文推理需要在目标实例上验证。
