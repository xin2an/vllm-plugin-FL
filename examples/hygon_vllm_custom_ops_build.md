# Hygon 平台编译 vLLM Custom Ops 说明

## 问题现象

如果使用下面方式安装 vLLM：

```bash
VLLM_TARGET_DEVICE=empty pip install -v --no-build-isolation -e . --no-deps
```

`enforce_eager=True` 时可能还能运行，但设置 `enforce_eager=False` 后会进入 vLLM compilation 路径，可能报错：

```text
AttributeError: '_OpNamespace' '_C' object has no attribute 'fused_add_rms_norm'
```

原因是 `VLLM_TARGET_DEVICE=empty` 会跳过设备相关 C++/HIP 扩展构建，因此不会生成或注册 vLLM 的 custom op，例如：

```python
torch.ops._C.fused_add_rms_norm
```

## 推荐安装方式

Hygon/DTK/HIP 环境应使用 ROCm/HIP 目标构建 vLLM：

```bash
cd /workspace/vllm-19/vllm_adapt_0190/src/vllm_official_0202

pip uninstall -y vllm

rm -rf build
find vllm -name "*.so" -delete

export VLLM_TARGET_DEVICE=rocm
export PYTORCH_ROCM_ARCH=gfx936
export MAX_JOBS=32
export CMAKE_BUILD_PARALLEL_LEVEL=32

pip install -v --no-build-isolation -e . --no-deps
```

也可以不显式设置 `VLLM_TARGET_DEVICE`，让 `setup.py` 根据 `torch.version.hip` 自动识别 ROCm；但为了避免误判，建议显式设置：

```bash
export VLLM_TARGET_DEVICE=rocm
```

## 注意 gfx936 架构支持

当前 vLLM 源码的 `CMakeLists.txt` 中，默认 `HIP_SUPPORTED_ARCHS` 可能没有包含 `gfx936`。

文件位置：

```text
/workspace/vllm-19/vllm_adapt_0190/src/vllm_official_0202/CMakeLists.txt
```

如果编译时报类似 “gfx936 not supported”，需要在 `HIP_SUPPORTED_ARCHS` 列表中加入：

```cmake
gfx936
```

示例：

```cmake
set(HIP_SUPPORTED_ARCHS "gfx906;gfx908;gfx90a;gfx936;gfx942;...")
```

## 编译后验证

安装完成后执行：

```bash
python - <<'PY'
import torch
import vllm._C

print("has fused_add_rms_norm:", hasattr(torch.ops._C, "fused_add_rms_norm"))
print("has fused_add_rms_norm_static_fp8_quant:", hasattr(torch.ops._C, "fused_add_rms_norm_static_fp8_quant"))
PY
```

期望至少看到：

```text
has fused_add_rms_norm: True
```

如果仍然是 `False`，说明 `vllm._C` 没有正确编译或没有被当前 Python 环境加载。

## 和 enforce_eager 的关系

`enforce_eager=True` 会绕开 vLLM 的 torch.compile/compilation backend，通常不依赖这条编译路径。

`enforce_eager=False` 会进入 compilation backend，代码中会访问：

```python
torch.ops._C.fused_add_rms_norm.default
```

因此如果要关闭 eager，必须确保 vLLM custom ops 已经正确编译并注册。

