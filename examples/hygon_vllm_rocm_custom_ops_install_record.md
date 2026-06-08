# Hygon/DTK 环境编译安装 vLLM ROCm Custom Ops 实战记录

本文记录在 Hygon 平台上，将 vLLM 从 `VLLM_TARGET_DEVICE=empty` 重新编译为 `VLLM_TARGET_DEVICE=rocm`，并成功生成 vLLM custom ops 的完整过程。

本次目标源码目录：

```bash
/workspace/vllm-19/vllm_adapt_0190/src/vllm_official_0202
```

本次没有修改 torch 环境，安装命令始终使用 `--no-deps`。

## 背景问题

之前机器上的 vLLM 是这样安装的：

```bash
VLLM_TARGET_DEVICE=empty pip install -v --no-build-isolation -e . --no-deps
```

这种方式可以跳过设备相关 C++/HIP 扩展编译，但会导致 vLLM custom ops 不存在。例如在 `enforce_eager=False` 或进入 vLLM compilation backend 时，可能报：

```text
AttributeError: '_OpNamespace' '_C' object has no attribute 'fused_add_rms_norm'
```

原因是 `vllm._C` 没有编译出来，也就没有注册：

```python
torch.ops._C.fused_add_rms_norm
```

## 当前环境

本次验证环境信息：

```text
torch: 2.9.0
torch.version.hip: 6.3.26045
HIP compiler: /opt/dtk/llvm/bin/clang++
HIP version detected by CMake: 6.3.26093
ROCm/DTK version detected by CMake: 6.3.3
GPU arch: gfx936
```

机器 GPU/HCU 显存查询结果显示每张卡约 64 GiB：

```text
HCU[0..7]: vram Total Memory (MiB): 65520
```

## 最终安装命令

进入 vLLM 源码目录：

```bash
cd /workspace/vllm-19/vllm_adapt_0190/src/vllm_official_0202
```

卸载旧的 empty 版本：

```bash
python3 -m pip uninstall -y vllm
```

清理旧构建产物：

```bash
rm -rf build
find vllm -name "*.so" -delete
```

使用 ROCm/HIP 目标重新安装：

```bash
VLLM_TARGET_DEVICE=rocm \
PYTORCH_ROCM_ARCH=gfx936 \
MAX_JOBS=32 \
CMAKE_BUILD_PARALLEL_LEVEL=32 \
python3 -m pip install -v --no-build-isolation -e . --no-deps
```

安装成功后版本为：

```text
vllm-0.20.3.dev0+gbc150f502.d20260520.rocm633
```

## 需要的源码补丁

当前 vLLM 源码直接用 ROCm 目标编译时，在 Hygon/DTK 6.3 环境下会遇到若干兼容问题。以下补丁是本次实际编译通过所需的修改。

### 1. CMakeLists.txt 增加 gfx936

文件：

```text
CMakeLists.txt
```

修改：

```diff
-set(HIP_SUPPORTED_ARCHS "gfx906;gfx908;gfx90a;gfx942;gfx950;gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201")
+set(HIP_SUPPORTED_ARCHS "gfx906;gfx908;gfx90a;gfx936;gfx942;gfx950;gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201")
```

作用：允许 `PYTORCH_ROCM_ARCH=gfx936` 通过 vLLM 的 ROCm 架构检查。

### 2. csrc/cuda_vec_utils.cuh 补 HIP bf16/fp16 头文件

文件：

```text
csrc/cuda_vec_utils.cuh
```

修改：

```diff
 #ifdef USE_ROCM
+  #include <hip/hip_bf16.h>
+  #include <hip/hip_fp16.h>
   #include <hip/hip_runtime.h>
 #else
```

解决的错误类型：

```text
error: use of undeclared identifier '__float22bfloat162_rn'
error: unknown type name '__hip_bfloat162'
error: use of undeclared identifier '__bfloat1622float2'
```

原因：当前 DTK 的 bfloat16 vector 类型和转换函数在 `hip_bf16.h` 中定义，单独包含 `hip_runtime.h` 时这里没有拿到完整声明。

### 3. csrc/fused_qknorm_rope_kernel.cu 避免重复定义 __syncwarp

文件：

```text
csrc/fused_qknorm_rope_kernel.cu
```

修改：

```diff
-  #if defined(HIP_VERSION) && HIP_VERSION < 70000000
+  #if defined(HIP_VERSION) && HIP_VERSION < 70000000 && \
+      !defined(HIP_ENABLE_WARP_SYNC_BUILTINS)
```

解决的错误：

```text
error: redefinition of '__syncwarp'
```

原因：编译参数里已经启用了：

```text
-DHIP_ENABLE_WARP_SYNC_BUILTINS
```

当前 DTK HIP 头文件已经提供了 `__syncwarp`，vLLM 源码中的 fallback 再定义一次会冲突。

### 4. csrc/quantization/gptq/compat.cuh 避免 ROCm half atomicAdd 冲突

文件：

```text
csrc/quantization/gptq/compat.cuh
```

修改：

```diff
-#if defined(__CUDA_ARCH__) || defined(USE_ROCM)
-  #if __CUDA_ARCH__ < 700 || defined(USE_ROCM)
+#if defined(__CUDA_ARCH__) && !defined(USE_ROCM)
+  #if __CUDA_ARCH__ < 700
 
 __device__ __forceinline__ void atomicAdd(half* address, half val) {
   atomicAdd_half(address, val);
 }
 
-    #if __CUDA_ARCH__ < 600 || defined(USE_ROCM)
+    #if __CUDA_ARCH__ < 600
 __device__ __forceinline__ void atomicAdd(half2* address, half2 val) {
   atomicAdd_half2(address, val);
 }
```

解决的错误：

```text
error: call to 'atomicAdd' is ambiguous
candidate function: __half atomicAdd(__half *const address, const __half val)
candidate function: void atomicAdd(half* address, half val)
```

原因：当前 DTK HIP 头文件已经提供 half/half2 的 `atomicAdd`，vLLM 的旧架构兼容实现再次定义同名函数，导致重载歧义。这里保留 CUDA 旧架构路径，ROCm 路径使用 HIP 自带实现。

### 5. csrc/cuda_compat.h 在 ROCm 分支使用 HIP API

文件：

```text
csrc/cuda_compat.h
```

修改：

```diff
-      cudaDeviceProp deviceProp;
-      cudaGetDevice(&device_id);
-      cudaGetDeviceProperties(&deviceProp, device_id);
+      hipDeviceProp_t deviceProp;
+      hipGetDevice(&device_id);
+      hipGetDeviceProperties(&deviceProp, device_id);
```

解决的错误：

```text
error: unknown type name 'cudaDeviceProp'
error: use of undeclared identifier 'cudaGetDevice'; did you mean 'hipGetDevice'?
```

原因：该代码块本身在 `USE_ROCM` 分支下，但仍使用 CUDA API 名称。HIP 编译时应使用 `hipDeviceProp_t`、`hipGetDevice` 和 `hipGetDeviceProperties`。

## 编译过程中的关键成功信号

CMake 配置阶段应看到：

```text
-- Target device: rocm
Building PyTorch for GPU arch: gfx936
-- HIP supported arches: gfx906;gfx908;gfx90a;gfx936;...
-- Enabling C extension.
-- Enabling moe extension.
```

最终构建阶段应看到：

```text
Linking HIP shared module _moe_C.abi3.so
Linking HIP shared module _rocm_C.abi3.so
Linking HIP shared module _C.abi3.so
Successfully built vllm
Successfully installed vllm-0.20.3.dev0+gbc150f502.d20260520.rocm633
```

生成的动态库位于：

```text
vllm/_C.abi3.so
vllm/_moe_C.abi3.so
vllm/_rocm_C.abi3.so
vllm/cumem_allocator.abi3.so
```

## 安装后验证

执行：

```bash
python3 - <<'PY'
import torch
import vllm

print("vllm version:", vllm.__version__)
print("torch:", torch.__version__)
print("torch.version.hip:", torch.version.hip)

import vllm._C
print("vllm._C import: ok")
print("has fused_add_rms_norm:", hasattr(torch.ops._C, "fused_add_rms_norm"))
print("has fused_add_rms_norm_static_fp8_quant:", hasattr(torch.ops._C, "fused_add_rms_norm_static_fp8_quant"))
print("has rms_norm:", hasattr(torch.ops._C, "rms_norm"))
PY
```

本次验证输出：

```text
vllm version: 0.20.3.dev0+gbc150f502.d20260520
torch: 2.9.0
torch.version.hip: 6.3.26045
vllm._C import: ok
has fused_add_rms_norm: True
has fused_add_rms_norm_static_fp8_quant: True
has rms_norm: True
```

其中最关键的是：

```text
vllm._C import: ok
has fused_add_rms_norm: True
```

这说明 vLLM custom ops 已经正确编译、加载并注册到 `torch.ops._C`。

## 常见警告说明

构建过程中可能出现：

```text
CMake Warning: Pytorch version >= 2.11.0 expected for ROCm build, saw 2.9.0 instead.
```

本次没有升级或替换 torch，仍然在 torch 2.9.0 + HIP 6.3 环境下完成了编译和验证。

也可能出现：

```text
Optional package hipsparselt not found
static library kineto_LIBRARY-NOTFOUND not found
```

本次这些是警告，不影响 `_C/_moe_C/_rocm_C` 编译完成。

## Docker 或其他设备迁移建议

在其他 Hygon/DTK Docker 或机器中复现时，建议按以下顺序排查：

1. 确认 torch 是 HIP 版本：

```bash
python3 - <<'PY'
import torch
print(torch.__version__)
print(torch.version.hip)
print(torch.version.cuda)
PY
```

期望 `torch.version.hip` 非空，`torch.version.cuda` 通常为 `None`。

2. 确认设备架构：

```bash
/opt/hyhal/bin/hy-smi
/opt/dtk/bin/rocm-smi --showmeminfo vram
```

Hygon 当前目标通常是：

```bash
export PYTORCH_ROCM_ARCH=gfx936
```

3. 确认 vLLM 不是 empty 版本：

```bash
python3 -m pip show vllm
```

如果版本后缀类似：

```text
.empty
```

说明之前是 empty target 安装，custom ops 大概率缺失。

4. 安装时必须使用：

```bash
export VLLM_TARGET_DEVICE=rocm
export PYTORCH_ROCM_ARCH=gfx936
```

5. 安装后必须验证：

```bash
python3 - <<'PY'
import torch
import vllm._C
print(hasattr(torch.ops._C, "fused_add_rms_norm"))
PY
```

期望输出：

```text
True
```

## 注意事项

- 不要使用 `VLLM_TARGET_DEVICE=empty` 来测试 `enforce_eager=False`，因为 compilation backend 会访问 custom ops。
- 本说明中的源码补丁是针对当前 vLLM 版本、DTK 6.3、gfx936 的实测结果。
- 如果换成其他 DTK/torch/vLLM 版本，补丁可能需要重新评估。
- 本次未修改 torch 环境，也未通过 `pip install` 安装依赖，所有安装命令均带 `--no-deps`。
