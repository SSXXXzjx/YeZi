# 栗子 🌰

栗子是一个 Linux 命令行工具，用本地视觉模型给图片打标签，也可以批量重命名和缩放。菜单和试跑结果由 Rich 显示，prompt-toolkit 提供终端输入和路径补全，运行任务时由 tqdm 显示进度。

## 安装和启动

将 `LiZi` 项目目录复制到 Linux，使用 Python 3.11 或更新版本。

```bash
cd LiZi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
lizi
```

运行打标签前，请按运行环境另行安装匹配版本的 PyTorch 和 torchvision。运行 8B 模型建议使用 NVIDIA GPU，并选择与显卡驱动匹配的 CUDA 版本。权重约 17 GB，推理还需要额外的显存或内存。CPU 也可加载，速度取决于硬件。 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)

### 复用已有的 PyTorch 2.5.1 + CUDA 12.4

在已安装 `torch 2.5.1+cu124` 和对应 torchvision 的 Python 3.11 环境中，直接执行下面的命令。版本约束会保留现有的 CUDA 版 Torch，并选择兼容的 Accelerate 和 Transformers。

```bash
python3.11 -m pip install -r requirements.txt \
  'torch==2.5.1+cu124' 'accelerate==1.15.0' 'transformers==5.13.1'
python3.11 -m pip install --no-deps .
python3.11 -m lizi
```

## 模型

已有模型时，在菜单里先填本地模型目录，或用 `--model-path`。路径优先级为 `--model-path` → `LIZI_MODEL_PATH` → `/hy-tmp/models/`。标签在本地生成。

默认模型为 `DreamFast/Qwen3-VL-8B-Heretic-1.3.0`。下面的下载命令保留附件的镜像和目录，并仅下载推理所需的根目录文件。 [模型文件列表](https://huggingface.co/DreamFast/Qwen3-VL-8B-Heretic-1.3.0/tree/main)

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download DreamFast/Qwen3-VL-8B-Heretic-1.3.0 \
  config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja \
  model.safetensors.index.json model-00001-of-00004.safetensors model-00002-of-00004.safetensors \
  model-00003-of-00004.safetensors model-00004-of-00004.safetensors \
  --local-dir /hy-tmp/models/
```

`--model-path` 应指向含有 `config.json` 和权重分片的文件夹。可以使用其他 Qwen3-VL Transformers 格式的本地模型。栗子为默认仓库缺少的图像预处理配置提供内置参数。 [基础模型的图像预处理配置](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/raw/main/preprocessor_config.json)

## 打标签

```bash
lizi tag ~/images --model-path /hy-tmp/models/
lizi tag ~/images --no-preview --prompt-file ./prompt.txt --format json -o ~/labels
```

- 默认按文件名排序，取前两张试跑。确认后保存试跑结果，并处理其余图片。只有一张图时就试跑一张。用 `--no-preview` 可以直接跑全量，也适用于脚本、后台和重定向输出。
- 默认提示词生成逗号分隔的英文视觉标签。`--prompt` 或 `--prompt-file` 会覆盖整段提示词。JSON 和 CSV 会按逗号或换行拆分标签。
- 默认写入图片目录下的 `tags/`，每张图一个 UTF-8 TXT 文件。可以用 `--format json` 或 `--format csv` 切换格式，用 `-o` 指定输出目录。
- 读取图片目录的当前一层，支持 JPG、JPEG、PNG、WebP、BMP 和 TIFF。

## 批量重命名、缩放和续跑

```bash
lizi rename ~/images --prefix sample
lizi resize ~/images --long-edge 1024 -o ~/images-small
lizi resume ~/labels
```

- 重命名默认输出到 `renamed/`，依次生成 `sample_000001.jpg` 这样的文件名。缩放默认输出到 `resized/`，保持长宽比，默认长边 1024 像素。两项操作都保留原图。
- 任一任务中按 `Ctrl+C` 可以中断。用 `lizi resume 输出目录` 恢复保存的参数并继续，已生成的文件会跳过。`lizi resume 输出目录 --no-preview` 可跳过尚未确认的试跑。
- 同一输出目录保存一份任务记录，任务继续时使用创建任务时的文件清单。启动不同参数的批次时请指定新的输出目录。首次写出结果前，可以修改参数后在同一输出目录重试。
- 隐藏目录 `.lizi/` 保存续跑记录。输出目录需要使用支持硬链接的文件系统，例如 ext4。

```bash
python -m unittest discover -s tests -v
```
