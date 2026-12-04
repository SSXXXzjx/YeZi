import json
import sys
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm


MODEL_ID = "DreamFast/Qwen3-VL-8B-Heretic-1.3.0"
DEFAULT_MODEL_PATH = Path("/hy-tmp/models")
MODEL_CATALOG = {
    MODEL_ID: "17.5 GB",
    "Qwen/Qwen3-VL-4B-Instruct": "8.9 GB",
}
DEFAULT_PROMPT = (
    "Label this image with concise English visual tags. Describe visible subjects, "
    "objects, clothing, actions, setting, viewpoint, composition, lighting, colors, "
    "and style when relevant. Avoid guesses and duplicate tags. "
    "Return only comma-separated tags."
)


class IncompleteModel(RuntimeError):
    pass


def catalog_path(root, model_id):
    return root if model_id == MODEL_ID else root / model_id.split("/")[-1]


def download_model(folder, model_id=MODEL_ID, *, progress_file=None):
    from huggingface_hub import snapshot_download

    if progress_file is None:
        progress_file = sys.stderr

    # The Hub supplies the actual byte counts and progress format. Bind its
    # bars to the same output stream as the rest of the CLI.
    class DownloadProgress(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)
            kwargs.update(file=progress_file, disable=False, dynamic_ncols=True)
            if kwargs.get("unit") == "B" and kwargs.get("bar_format"):
                if kwargs.get("desc") == "Downloading bytes":
                    # Xet compression and cache hits make the transfer total unknown.
                    kwargs["bar_format"] = "{desc}: {bar}| {n_fmt} [{elapsed}, {rate_fmt}]"
                else:
                    kwargs["bar_format"] = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
            super().__init__(*args, **kwargs)

    tqdm.write("正在获取 Hugging Face 模型文件清单…", file=progress_file)
    progress_file.flush()
    try:
        snapshot_download(
            repo_id=model_id, local_dir=folder,
            allow_patterns=[
                "config.json", "generation_config.json", "tokenizer.json",
                "tokenizer_config.json", "chat_template.jinja", "chat_template.json",
                "preprocessor_config.json", "video_preprocessor_config.json", "vocab.json", "merges.txt",
                "model.safetensors", "model.safetensors.index.json", "model-*.safetensors",
            ],
            ignore_patterns=["*/*"],
            tqdm_class=DownloadProgress,
        )
        check_model(folder)
    except Exception as error:
        raise RuntimeError(f"模型下载失败。可重试下载或用 /model 指定本地模型目录。{error}") from error


def check_model(folder):
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise IncompleteModel(
            f"目录缺少 config.json：{folder}。请用 /model 或 --model-path 指定本地模型目录。"
        ) from error
    except (OSError, ValueError) as error:
        raise ValueError(f"模型目录的 config.json 无法读取：{folder}") from error
    if not isinstance(config, dict) or config.get("model_type") != "qwen3_vl":
        raise ValueError("模型目录必须包含 Qwen3-VL 的 Transformers 格式权重")
    names = {"tokenizer.json", "tokenizer_config.json"}
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            if not shards or any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
                raise ValueError("无效的权重文件名")
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"权重索引无效：{index}") from error
        names.update(shards)
    else:
        names.add("model.safetensors")
    missing = sorted(name for name in names if not (folder / name).is_file() or not (folder / name).stat().st_size)
    if missing:
        raise IncompleteModel(f"模型文件缺失或为空：{', '.join(missing)}")


def load_processor(folder):
    from transformers import (
        AutoImageProcessor,
        AutoTokenizer,
        Qwen2VLImageProcessor,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    template = folder / "chat_template.jinja"
    json_template = folder / "chat_template.json"
    if template.is_file():
        chat_template = template.read_text(encoding="utf-8")
    elif json_template.is_file():
        chat_template = json.loads(json_template.read_text(encoding="utf-8"))["chat_template"]
    else:
        chat_template = tokenizer.chat_template
    if not chat_template:
        raise ValueError(f"模型缺少对话模板：{folder}")
    # The default checkpoint ships no preprocessor_config.json. Its base model uses
    # Qwen2VLImageProcessor with patch size 16, temporal patch size 2 and merge size 2.
    pixel_budget = {"shortest_edge": 64 * 32**2, "longest_edge": 1280 * 32**2}
    if (folder / "preprocessor_config.json").is_file():
        image_processor = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
        image_processor.size = pixel_budget
    else:
        image_processor = Qwen2VLImageProcessor(
            size=pixel_budget, patch_size=16, temporal_patch_size=2, merge_size=2,
            image_mean=[0.5] * 3, image_std=[0.5] * 3,
        )
    return Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
        chat_template=chat_template,
    )


class LocalTagger:
    def __init__(self, folder, download_missing=None):
        self.folder = Path(folder)
        self.model = None
        self.download_missing = download_missing

    def ensure_model(self):
        try:
            check_model(self.folder)
        except IncompleteModel:
            if self.download_missing is None:
                raise
            self.download_missing(self.folder)
            check_model(self.folder)

    def load(self):
        try:
            self.ensure_model()
            import torch
            from transformers import Qwen3VLForConditionalGeneration
            from transformers.utils import is_accelerate_available

            self.torch = torch
            self.processor = load_processor(self.folder)
            cuda = torch.cuda.is_available()
            dtype = torch.bfloat16 if not cuda or torch.cuda.is_bf16_supported() else torch.float16
            # Transformers requires Accelerate for device_map, even for a single device.
            auto_place = cuda and is_accelerate_available()
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.folder, dtype=dtype, device_map="auto" if auto_place else None,
                attn_implementation="sdpa", local_files_only=True, use_safetensors=True,
            )
            if cuda and not auto_place:
                model.to("cuda")
            self.model = model.eval()
        except ImportError as error:
            raise RuntimeError(
                "模型依赖加载失败。请在已有 PyTorch 和匹配 torchvision 的 Python 环境中启动叶子。"
                f"{error}"
            ) from error
        except (OSError, ValueError, RuntimeError) as error:
            raise RuntimeError(f"模型加载失败。{error}") from error

    def generate(self, path, prompt):
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if self.model is None:
            self.load()
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.get_input_embeddings().weight.device)
        inputs.pop("token_type_ids", None)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=384)
        tokens = output[:, inputs["input_ids"].shape[1]:]
        tags = self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        if not tags:
            raise ValueError("模型返回了空标签")
        return tags
