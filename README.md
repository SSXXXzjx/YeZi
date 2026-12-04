# 叶子

叶子是一个 Linux 命令行工具，用本地视觉模型给图片打标签，也可以批量重命名和缩放。菜单和试跑结果由 Rich 显示，prompt-toolkit 提供终端输入和路径补全，运行任务时由 tqdm 显示进度。

## 安装和启动

将 `LiZi` 项目目录复制到 Linux。使用 Python 3.11 或更新版本。需要打标签时，先进入已经安装 PyTorch（2.4 或更新版本）和匹配 torchvision 的 Python 环境，再执行安装。

```bash
cd LiZi
python -m pip install .
yezi
```

安装依赖时会复用你当前环境提供的 PyTorch 和 torchvision，项目的安装依赖无需解析这两个包。这套安装方式也适用于已经带有 `torch 2.5.1+cu124` 的容器。单独安装依赖可用 `python -m pip install -r requirements.txt`。

打标签时，叶子优先使用本机 CUDA，CPU 也可运行。环境中已有 Accelerate 时，CUDA 推理可自动分配设备；否则整个模型放在当前 CUDA 设备上。默认 8B 模型权重约 17 GB，推理还需要额外的显存或内存。批量重命名和缩放可直接使用。

### 更新已有安装

如果之前用普通方式安装，拉取代码后还要更新终端入口。在原来运行叶子的 Python 环境中执行：

```bash
cd /hy-tmp/LiZi
git pull --ff-only
python3.11 -m pip install -e .
yezi
```

用 `-e` 安装后，`yezi` 直接读取这个代码目录。以后只更新 Python 源码时，拉取后重新启动即可。依赖或命令入口有变化时再运行安装命令。旧命令 `lizi` 仍可用。在仓库目录中用 `python3.11 -m lizi` 也能直接启动当前源码。

## 模型

已有模型时，用 `/model` 填写本地目录，或在命令行使用 `--model-path`。也可以通过 `LIZI_MODEL_PATH` 设置模型目录。

未设置模型路径时，叶子先检查 `/hy-tmp/models/`。缺少默认模型时，交互终端会询问是否下载 `DreamFast/Qwen3-VL-8B-Heretic-1.3.0`，约 17.5 GB。输入 `y` 确认，直接回车取消。下载读取 `HF_ENDPOINT` 设置，可在启动前指定镜像。也可以使用下面的命令手动下载。 [模型文件列表](https://huggingface.co/DreamFast/Qwen3-VL-8B-Heretic-1.3.0/tree/main)

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download DreamFast/Qwen3-VL-8B-Heretic-1.3.0 \
  config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja \
  model.safetensors.index.json model-00001-of-00004.safetensors model-00002-of-00004.safetensors \
  model-00003-of-00004.safetensors model-00004-of-00004.safetensors \
  --local-dir /hy-tmp/models/
```

`--model-path` 应指向含有 `config.json` 和权重分片的文件夹。可以使用其他 Qwen3-VL Transformers 格式的本地模型。叶子为默认仓库缺少的图像预处理配置提供内置参数。 [基础模型的图像预处理配置](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/raw/main/preprocessor_config.json)

## 交互式命令

设置好后，输入 `/run /path/to/images` 并按 Enter，即可用当前设置开始打标签。只输入 `/run` 或 `run` 会提示填写图片目录。直接输入图片目录也可以开始。

用 `/help` 查看命令列表。输入 `/` 或 `\` 查看补全候选，按 Tab 补全命令、选项或目录。路径可以包含空格。

| 命令 | 用途 |
| --- | --- |
| `/model /hy-tmp/models/` | 指定本地模型目录 |
| `/prompt 你的提示词` | 设置提示词，可用 `/prompt default` 恢复默认 |
| `/prompt-file ~/prompt.txt` | 从 UTF-8 文件读取提示词 |
| `/output ~/labels` | 指定输出目录，可用 `/output default` 恢复默认 |
| `/format txt` | 切换 `txt`、`json` 或 `csv` |
| `/preview off` | 关闭两张图试跑，输入 `/preview on` 开启 |
| `/zip off` | 关闭自动打包，输入 `/zip on` 开启 |
| `/tools` | 查看批量重命名和缩放，用 `/tools rename` 或 `/tools resize` 进入 |
| `/resume ~/labels` | 从输出目录继续已保存的任务 |
| `/settings`、`/help`、`/exit` | 查看设置、查看全部命令、退出 |

输入 `/zip` 打开打包设置，用 ↑↓ 选择「开启」「关闭」或「返回」，按 Enter 确认。其他设置菜单可输入选项编号并按 Enter，直接按 Enter 可返回。交互设置作用于当前会话。已创建的任务会保存当时的设置，续跑时直接读取。

## 打标签

```bash
yezi tag ~/images --model-path /hy-tmp/models/
yezi tag ~/images --no-preview --prompt-file ./prompt.txt --format json -o ~/labels
```

- 默认按文件名排序，取前两张试跑。确认后保存试跑结果，并处理其余图片。只有一张图时就试跑一张。用 `--no-preview` 可以直接跑全量，也适用于脚本、后台和重定向输出。
- 默认提示词生成逗号分隔的英文视觉标签。`--prompt` 或 `--prompt-file` 会覆盖整段提示词。JSON 和 CSV 会按逗号或换行拆分标签。
- 默认写入图片目录下的 `tags/`，每张图一个 UTF-8 TXT 文件。可以用 `--format json` 或 `--format csv` 切换格式，用 `-o` 指定输出目录。
- 打标签全部成功后，默认在输出目录生成 `dataset.zip`。包内的 `images/` 和 `labels/` 按文件主名配对，输出目录中的散装标签继续可用。用 `--no-zip` 关闭打包。也可用 `yezi resume 输出目录 --zip` 为已有任务补打包。
- 读取图片目录的当前一层，支持 JPG、JPEG、PNG、WebP、BMP 和 TIFF。

## 批量重命名、缩放和续跑

```bash
yezi rename ~/images --prefix sample
yezi resize ~/images --long-edge 1024 -o ~/images-small
yezi resume ~/labels
```

- 重命名默认输出到 `renamed/`，依次生成 `sample_000001.jpg` 这样的文件名。缩放默认输出到 `resized/`，保持长宽比，默认长边 1024 像素。两项操作都保留原图。
- 任一任务中按 `Ctrl+C` 可以中断。用 `yezi resume 输出目录` 恢复保存的参数并继续，已生成的文件会跳过。`yezi resume 输出目录 --no-preview` 可跳过尚未确认的试跑。
- 同一输出目录保存一份任务记录，任务继续时使用创建任务时的文件清单。启动不同参数的批次时请指定新的输出目录。首次写出结果前，可以修改参数后在同一输出目录重试。
- 隐藏目录 `.lizi/` 保存续跑记录。输出目录需要使用支持硬链接的文件系统，例如 ext4。

```bash
python -m unittest discover -s tests -v
```
