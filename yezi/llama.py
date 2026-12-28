"""Build the CUDA llama-server on a Hengyuan cloud instance without starting it."""

import http.client
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

from filelock import FileLock, Timeout

ROOT = Path("/hy-tmp")
SERVER = ROOT / "llama.cpp-af0cdb0a1e502a5610e4d44cb2047d27208f8c60/build/bin/llama-server"


def deploy():
    if not sys.platform.startswith("linux") or not ROOT.is_dir():
        raise RuntimeError("请在已挂载 /hy-tmp 的恒源云 Linux GPU 实例内执行")
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("未检测到 NVIDIA 驱动，请检查 GPU 实例")
    try:
        with FileLock(str(ROOT / ".yezi-llama.lock"), timeout=0):
            subprocess.run(["nvidia-smi", "-L"], check=True)
            build_server()
    except Timeout as error:
        raise RuntimeError("已有 llama.cpp 部署正在进行") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("检查 llama-server 超时，请检查驱动") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{error.cmd[0]} 执行失败。{error.stdout or '请检查上方输出'}") from error
    except zipfile.BadZipFile as error:
        raise RuntimeError("源码 ZIP 损坏，请重新上传") from error
    return SERVER


def cuda_architecture():
    result = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                            capture_output=True, text=True)
    versions = [v.strip() for v in result.stdout.splitlines() if v.strip()]
    if result.returncode or not versions or not all(re.fullmatch(r"\d+\.\d", v) for v in versions):
        raise RuntimeError("无法检测 GPU 计算能力，请检查 nvidia-smi")
    return ";".join(sorted({v.replace(".", "") for v in versions}, key=int))


def install_packages(packages):
    if not packages:
        return
    if os.geteuid() != 0 or not shutil.which("apt-get"):
        raise RuntimeError(f"缺少 {packages}，自动安装需要 Ubuntu root 环境")
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    subprocess.run(["apt-get", "update"], check=True, env=env)
    subprocess.run(["apt-get", "install", "-y", "--no-install-recommends", *sorted(packages)],
                   check=True, env=env)


def compilers():
    roots = [Path(os.environ[k]) for k in ("CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT")
             if os.environ.get(k)]
    roots.extend([Path("/usr/local/cuda"), *sorted(Path("/usr/local").glob("cuda-*"), reverse=True)])
    names = [os.environ.get("CUDACXX"), "nvcc", *(str(root / "bin/nvcc") for root in roots)]
    return list(dict.fromkeys(path for name in names if name and (path := shutil.which(name))))


def choose_compiler(arch):
    found = compilers()
    if not found:
        install_packages({"cuda-toolkit-12-8"})
        found = compilers()
    for compiler in found:
        result = subprocess.run([compiler, "--list-gpu-code"], capture_output=True, text=True)
        codes = set(re.findall(r"\bsm_(\d+)\b", result.stdout))
        if not result.returncode and set(arch.split(";")) <= codes:
            print(f"使用 {compiler} · CUDA 架构 {arch}", flush=True)
            return compiler
    raise RuntimeError(f"没有找到支持 SM {arch} 的 nvcc，请检查 CUDA Toolkit 版本或设置 CUDACXX")


def cache_arch(build):
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        return set()
    data = cache.read_text(errors="replace")
    match = re.search(r"(?m)^CMAKE_CUDA_ARCHITECTURES:[^=]+=(.*)$", data)
    if not match or re.search(r"(?m)^GGML_CUDA:\w+=(OFF|FALSE|0)$", data):
        return set()
    return {code.removesuffix("-real").removesuffix("a") for code in match[1].strip().split(";")}


def verify_server(arch, nvcc=None):
    if not SERVER.is_file() or not os.access(SERVER, os.X_OK):
        raise RuntimeError(f"未找到可执行文件 {SERVER}")
    inspector = (shutil.which(str(Path(nvcc).with_name("cuobjdump"))) if nvcc else None) or shutil.which("cuobjdump")
    library = next((path for path in sorted(SERVER.parent.glob("libggml-cuda.so*")) if path.is_file()), None)
    if inspector and library:
        result = subprocess.run([inspector, "--list-elf", str(library)], capture_output=True, text=True)
        actual = set(re.findall(r"\bsm_(\d+)[af]?\b", result.stdout))
        if actual and not set(arch.split(";")) <= actual:
            raise RuntimeError(f"CUDA 动态库架构 {sorted(actual)} 不包含 {arch}")
    devices = subprocess.run([str(SERVER), "--list-devices"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, timeout=45)
    print(devices.stdout, flush=True)
    if devices.returncode or not re.search(r"CUDA\d+:", devices.stdout):
        raise RuntimeError("llama-server 未识别到 CUDA 设备，请检查驱动和编译日志")


def build_jobs():
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 2
    jobs = min(8, cores)
    # A cloud container may see the host's full CPU and RAM in /proc.
    group = Path("/sys/fs/cgroup")
    try:
        quota, period = (group / "cpu.max").read_text().split()
        if quota.isdigit():
            jobs = min(jobs, int(quota) // int(period))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    try:
        free = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
        if (group / "memory.max").exists():
            limit = (group / "memory.max").read_text().strip()
            if limit.isdigit():
                free = min(free, int(limit) - int((group / "memory.current").read_text()))
        jobs = min(jobs, free // (3 * 1024**3))
    except (OSError, IndexError, ValueError):
        pass
    return max(1, jobs)


def build_server():
    arch = cuda_architecture()
    build = SERVER.parents[1]
    source = build.parent
    previous = cache_arch(build)
    print(f"当前 GPU 架构 {arch} · 已有构建 {', '.join(sorted(previous)) or '未知'}", flush=True)
    if SERVER.is_file() and set(arch.split(";")) <= previous:
        try:
            verify_server(arch)
            print("架构匹配，复用现有 llama-server")
            return
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"原程序检查未通过，重新编译。{error}", flush=True)

    if shutil.disk_usage(ROOT).free < 4 * 1024**3:
        raise RuntimeError("编译前请在 /hy-tmp 至少预留 4 GiB 空间")
    nvcc = choose_compiler(arch)
    packages = {"g++": "build-essential", "make": "build-essential",
                "gcc": "build-essential", "cmake": "cmake"}
    missing = {package for tool, package in packages.items() if not shutil.which(tool)}
    if not Path("/usr/include/openssl/ssl.h").exists():
        missing.add("libssl-dev")
    if missing:
        install_packages(missing)
    subprocess.run([nvcc, "--version"], check=True)
    if not (source / "CMakeLists.txt").is_file():
        if source.exists():
            raise RuntimeError(f"源码目录不完整，请先检查 {source}")
        prepare_source(source)
    jobs = build_jobs()
    print(f"开始编译 llama-server · SM {arch} · 并行任务 {jobs}", flush=True)
    # Keep the original absolute CMake build path and put the old tree back on failure.
    backup = None
    if build.exists():
        backup = build.rename(source / f"build.previous-{time.time_ns()}")
        print(f"保留旧构建 {backup}", flush=True)
    try:
        subprocess.run(["cmake", "-S", str(source), "-B", str(build),
                        "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
                        f"-DCMAKE_CUDA_COMPILER={nvcc}",
                        f"-DCUDAToolkit_ROOT={Path(nvcc).resolve().parents[1]}",
                        f"-DCMAKE_CUDA_ARCHITECTURES:STRING={arch}", "-DLLAMA_BUILD_SERVER=ON",
                        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                        "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF",
                        "-DLLAMA_CONNECT=OFF"], check=True)
        subprocess.run(["cmake", "--build", str(build), "--target",
                        "llama-server", "-j", str(jobs)], check=True)
        if not set(arch.split(";")) <= cache_arch(build):
            raise RuntimeError("编译架构与当前 GPU 不符，请核对 CMakeCache.txt")
        verify_server(arch, nvcc)
    except BaseException:
        if build.exists():
            build.rename(source / f"build.failed-{time.time_ns()}")
        if backup:
            backup.rename(build)
        raise


def prepare_source(source):
    archive = ROOT / (source.name + ".zip")
    revision = source.name.split("-")[-1]
    if not zipfile.is_zipfile(archive):
        print("正在下载固定版本 llama.cpp 源码")
        urls = [f"https://github.com/ggml-org/llama.cpp/archive/{revision}.zip",
                f"https://codeload.github.com/ggml-org/llama.cpp/zip/{revision}"]
        for url in urls:
            partial = None
            try:
                with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as out:
                    partial = Path(out.name)
                    with urllib.request.urlopen(url, timeout=60) as response:
                        shutil.copyfileobj(response, out)
                if zipfile.is_zipfile(partial):
                    partial.replace(archive)
                    break
            except (OSError, http.client.HTTPException) as error:
                print("源码下载失败", error)
            finally:
                if partial is not None:
                    partial.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"GitHub 连接失败，可将源码 ZIP 放在 {archive} 后重试")
    with tempfile.TemporaryDirectory(dir=ROOT) as temp, zipfile.ZipFile(archive) as zipped:
        for item in zipped.namelist():
            if not item.startswith(source.name + "/") or ".." in Path(item).parts:
                raise RuntimeError("源码包目录不匹配")
        zipped.extractall(temp)
        (Path(temp) / source.name).rename(source)
