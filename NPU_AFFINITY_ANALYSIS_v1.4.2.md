# TorchMetrics v1.4.2 NPU 亲和性分析

生成日期：2026-06-12

## 分析结论

TorchMetrics v1.4.2 在 Ascend950PR、CANN 9.0.0、`torch-npu 2.10.0` 环境下具备较好的主干 NPU 亲和性。分类、回归、检索、分割、基础文本、聚合和 wrapper 这类指标主要依赖 PyTorch tensor 的逐元素计算、比较、统计计数、reduce、top-k、排序、状态累积和字典/列表状态管理，实测可以迁移到 NPU 并与 CPU 输出对齐。

但这个项目不能简单归类为“全量 NPU 原生支持”。风险集中在三类路径：第一类是图像局部窗口统计，尤其是 reflect padding、grouped convolution、局部方差/协方差、跨尺度下采样组合后出现明显数值差异；第二类是当前 NPU 后端尚未完整覆盖的算子，例如 `torch.linalg.solve`、`torch.nansum`、部分 `lgamma` 和整型 `argsort`；第三类是源码中少量 CPU 常量与 NPU tensor 混用，导致本来可以适配的指标在 NPU 上直接报错。

因此，本次结论是：TorchMetrics 的主干统计型 metric 与 NPU 适配度高，状态管理和组合能力可用；图像窗口类、部分音频线性代数、nominal/clustering 边界实现、多卡 HCCL collective 和依赖模型的指标需要专项处理后才能作为稳定 NPU 能力交付。

## 已验证的 NPU 计算路径

本次实测的 NPU 友好路径比较清晰。分类、回归、检索和分割指标大量使用阈值化、`argmax`、boolean mask、`sum/mean/max/min`、`sqrt/log/exp/clamp/where`、`topk`、`bincount`、`unique`、`cumsum`、`scatter_add`、混淆矩阵和 contingency matrix 统计。这些路径在本轮小中型输入上均能跑通，并且 CPU/NPU parity 通过。下表按 NPU 功能和算子模式归纳，不把项目功能列表当作支持矩阵。

| NPU 功能/算子模式 | 实测状态 | 验证方式 | 边界说明 |
| --- | --- | --- | --- |
| Tensor 设备迁移与 Metric state 驻留：`.to("npu")`、scalar/tensor/list state、dict/list 容器状态 | 支持 | metric 对象迁移到 NPU 后执行 `update`/`compute`，输出与 CPU 对齐 | 说明 TorchMetrics 的状态管理可以落到 NPU；不等价于所有 state 同步都支持分布式 collective。 |
| 逐元素数值算子：加减乘除、平方、绝对值、`sqrt`、`log`、`exp`、`log10`、`clamp`、`where` | 支持 | 回归、分类统计、音频比例、简单图像统计路径均通过 parity | 本轮按 float32 判断；double dtype 已观察到被转换为 float 的 warning。 |
| 比较与掩码：阈值化、`eq/ne/gt/ge`、boolean mask、条件索引、`argmax` | 支持 | binary、multiclass、multilabel 和 mask 统计路径通过 | 对分类、分割、检索等主干统计路径影响最大，当前未发现正确性阻塞。 |
| reduce 与累计：`sum`、`mean`、`min`、`max`、`cat`、`stack`、`cumsum` | 支持 | 统计累加、曲线构造、running/window 聚合路径通过 | `cumsum` 当前功能可用；性能未按大规模输入单独评估。 |
| 计数与离散标签统计：`bincount`、`unique`、contingency/confusion matrix、`scatter_add` | 支持 | 分类混淆矩阵、nominal 统计、聚类统计、panoptic 预处理路径通过 | TheilsU 的问题不在计数矩阵本身，而在后续 `nansum`。 |
| 排序与 top-k：`sort`、`argsort`、`topk`、ranking 曲线计算 | 功能支持，有 fallback 风险 | AUROC/ROC/PR、retrieval、ranking、Spearman/Kendall 相关路径通过 | 整型 `ArgSort` 观察到 AiCPU 执行 warning，大规模排序需要单独压测。 |
| 概率与 logits 路径：softmax、概率归一化和目标索引 gather | 支持 | logits 输入的分类指标和 Perplexity 路径通过 | 字符串文本指标不是重 NPU kernel 负载；这里主要指 tensor/logit 计算。 |
| 简单图像数值路径：全局差分、平方误差、角度计算、滑窗聚合、Total Variation 差分 | 支持 | 不依赖复杂局部协方差的图像路径通过 | 不应外推到 SSIM/UQI/VIF 这类 reflect padding + grouped convolution + 局部统计组合。 |
| 音频比例类路径：点积、范数、能量比、`log10`、PIT 置换比较 | 支持 | SNR、SI-SNR、SI-SDR、Complex SI-SNR、SA-SDR、PIT 路径通过 | 不覆盖 SDR 的 `torch.linalg.solve`，后者当前会 fallback 到 CPU 并产生数值差异。 |

Metric 状态迁移也表现稳定。`add_state` 注册的 scalar、tensor、list state 可以随 metric `.to("npu:0")` 迁移，`MetricCollection`、`ClasswiseWrapper`、`MinMaxMetric`、`Running`、`MultioutputWrapper`、`MultitaskWrapper`、`MetricTracker`、`BootStrapper`、`FeatureShare` 均完成了 NPU 计算与 CPU 对齐。这说明项目层面的 metric 组合机制对 NPU 没有明显结构性障碍。

文本指标要区分两种情况。BLEU、ROUGE、WER、CER、EditDistance、SQuAD 等字符串类指标虽然可以在 NPU metric 对象上完成状态管理和输出对齐，但核心计算仍偏 Python 字符串处理，不能视为 NPU kernel 亲和的重点。Perplexity 不同，它走 logits 和 target tensor 路径，覆盖了 softmax、概率归一化和目标索引 gather 类数值计算，本轮在 NPU 上通过。

后四张卡的单卡执行也通过。设置 `ASCEND_RT_VISIBLE_DEVICES=4,5,6,7` 后，在可见 `npu:0..3` 上分别执行 BinaryAUROC、MulticlassF1、Spearman、RetrievalNDCG、MeanIoU、PSNR、SI-SNR，四张卡结果一致。这个结论只说明单进程逐卡执行可用，不等价于 HCCL 多进程同步已经可用。

## fallback 与性能风险

实测中有几类 fallback 不影响所有用例的正确性，但会影响性能或“纯 NPU”判断。

| 路径 | 观察 | 影响 |
| --- | --- | --- |
| 整型排序 | `ArgSort can not support dtype int32 or int64 on AiCore, running on AiCpu` | AUROC、ROC、PR curve、Spearman、retrieval、ranking 类指标可以算对，但大规模输入会受 AiCPU 排序影响。 |
| double dtype | `Device do not support double dtype now, dtype cast replace with float` | 本轮按 float32 亲和判断；如果业务需要严格 float64 精度，不能直接沿用本结论。 |
| `torch.linalg.solve` | `aten::_linalg_solve_ex.result` fallback 到 CPU | 直接影响 SDR，不适合作为纯 NPU 指标路径。 |
| `torch.lgamma` | `aten::lgamma.out` fallback 到 CPU | AMI 等聚类互信息指标功能通过，但存在性能风险。 |
| tensor base format | `Cannot create tensor with interal format... base format` | 当前未造成正确性失败，但说明部分 tensor 创建未走 Ascend 内部优化格式。 |

这些 fallback 建议在后续性能复现中单独采样。功能正确通过并不代表吞吐、延迟和 HBM 行为已经满足实际训练或评估流水线要求。

## 阻塞项分析

阻塞项按 NPU 功能和算子路径归纳如下。这里的“阻塞”既包括明确报错，也包括 CPU/NPU 数值差异超过阈值、底层 fallback 导致不能声明纯 NPU 路径，以及当前环境缺少必要依赖而无法进入对应 NPU 验证链路的情况。

| 阻塞的 NPU 功能/算子路径 | 实测现象 | 影响范围 | 判断 |
| --- | --- | --- | --- |
| reflect padding + grouped `conv2d/conv3d` + 局部均值/方差/协方差组合 | 多个图像窗口指标 CPU/NPU 差异明显，UQI 小窗口样例出现异常负值 | SSIM、MS-SSIM、UQI、VIF、SpatialCorrelation、D_lambda、D_s、QNR | 属于正确性阻塞，不能按“卷积可运行”直接推断整条窗口统计链路亲和。 |
| `torch.linalg.solve` / `aten::_linalg_solve_ex.result` | NPU 后端不支持并 fallback 到 CPU，SDR 输出与 CPU 参考存在差异 | SDR 的滤波器求解路径 | 不能声明纯 NPU 支持；需要替换实现、等待后端支持，或显式接受 CPU fallback。 |
| `torch.nansum` | TheilsU 的 conditional entropy 计算报 `NansumKernelNpuOpApi`，error code `161002` | nominal 条件熵路径 | 明确算子阻塞，可考虑用 mask 过滤 NaN 后再 reduce。 |
| CPU 常量与 NPU tensor 混用 | `torch.allclose(..., tensor(0))` 或 `torch.tensor(0.0)` 触发 device mismatch | FowlkesMallowsIndex、NormalizedMutualInfoScore | 这是源码 device placement 问题，修复成本低于算子级适配。 |
| HCCL NPU tensor collective | HCCL 进程组可初始化，但 `all_reduce` 在 `HCCLUtils.cpp:140` 报 error code `4` | TorchMetrics 分布式 state sync 的底层 collective | 分布式同步被后端 collective 阻塞，需先解决 HCCL 环境或后端问题。 |
| 依赖型模型/后处理链路 | 当前环境缺少 `torchvision`、`torch_fidelity`、`transformers`、`torchaudio` 等依赖，无法进入 NPU 路径 | detection mAP/IoU 系列、FID/KID/Inception/MIFID、CLIP、PESQ/STOI/SRMR 等 | 属于部署依赖阻塞，不应写成已确认的 NPU 算子不支持。 |

图像窗口统计是最明显的正确性风险。`StructuralSimilarityIndexMeasure` 在 `src/torchmetrics/functional/image/ssim.py` 中使用 reflect padding、gaussian/uniform kernel、`F.conv2d(..., groups=channel)` 或 `F.conv3d`，再计算局部均值、方差和协方差；`UniversalImageQualityIndex` 在 `src/torchmetrics/functional/image/uqi.py` 中使用类似的 reflect padding、gaussian kernel 和 grouped `conv2d`。本轮 SSIM、MS-SSIM、UQI、VIF、SpatialCorrelation、D_lambda、D_s、QNR 均出现 CPU/NPU 差异，其中 UQI 小窗口样例 CPU 为 `0.64329141`，NPU 为 `-78.06829071`；MS-SSIM CPU 为 `0.99912977`，NPU 为 `0.93964785`；VIF CPU 为 `1.06493902`，NPU 为 `1.64722955`。这类指标不能只看单个卷积算子是否可运行，而要看 padding、卷积、窗口裁剪、局部统计和数值保护的组合是否稳定。

音频 SDR 的阻塞更直接。`SignalDistortionRatio` 在 `src/torchmetrics/functional/audio/sdr.py` 中先转 double，再计算 autocorr/crosscorr，构造 Toeplitz 矩阵，最终调用 `torch.linalg.solve` 求解滤波器。当前 NPU 后端对相关 linalg 路径不完整，运行时 fallback 到 CPU，并且 `filter_length=8` 样例 CPU 为 `26.1484318`、NPU 为 `26.0765724`，差异超过阈值。相比之下，SNR、SI-SNR、SI-SDR、Complex SI-SNR、SA-SDR 和 PIT 都通过，说明问题集中在 SDR 的线性求解路径，而不是音频类整体不可用。

nominal 和 clustering 的失败主要来自具体算子或设备放置。`TheilsU` 在 `src/torchmetrics/functional/nominal/theils_u.py` 的 conditional entropy 中调用 `torch.nansum(p_xy_m * torch.log(...))`，NPU 报 `NansumKernelNpuOpApi`，error code `161002`。`FowlkesMallowsIndex` 在 `src/torchmetrics/functional/clustering/fowlkes_mallows_index.py` 中执行 `torch.allclose(tk, tensor(0))`，`NormalizedMutualInfoScore` 在 `src/torchmetrics/functional/clustering/normalized_mutual_info_score.py` 中执行 `torch.allclose(mutual_info, torch.tensor(0.0), ...)`，两者都会把 CPU 常量与 NPU tensor 混用。这类问题不像图像窗口统计那样需要重做数值分析，优先修源码中的 device placement 就有机会解决。

HCCL 分布式同步目前被后端 collective 阻塞。`torchrun --standalone --nproc_per_node=2` 可以让两个进程初始化 HCCL 进程组，但在 NPU tensor `all_reduce` 时，`torch_npu` 报 `create_config: ../torch_npu/csrc/distributed/HCCLUtils.cpp:140`，error code `4`。TorchMetrics 的分布式 state sync 依赖底层 collective，因此在这个问题解决前，不能声明多进程 NPU 指标同步可用。

依赖型能力没有被归为 NPU 算子失败。检测中的 IoU/GIoU/CIoU/DIoU/mAP 受 `torchvision`、`pycocotools` 或 `faster_coco_eval` 限制；图像中的 FID/KID/Inception/MIFID 受 `torch_fidelity` 限制，LPIPS/PPL 受 `torchvision` 或模型权重限制；多模态 CLIPScore/CLIP-IQA 受 `transformers` 与模型权重限制；音频 PESQ/STOI/SRMR 受 `pesq`、`pystoi`、`gammatone`、`torchaudio` 限制。当前环境未安装这些包，因此结论是部署环境阻塞，不是已确认的 NPU kernel 不支持。

## 适配建议

后续如果要把这套复现推进到可交付的 NPU 适配，优先级应放在能直接提升可用面的点上。第一，先修 `FowlkesMallowsIndex` 和 `NormalizedMutualInfoScore` 的 CPU 常量问题，统一用 `device=tensor.device` 创建常量；这类改动小，回归风险低。第二，对 TheilsU 避开 `torch.nansum` 或增加 NPU 兼容实现，例如用 mask 过滤 NaN 后再求和。第三，SDR 要么等待 `torch.linalg.solve` 的 NPU 支持，要么引入明确可控的 CPU fallback 标记，不能在报告中伪装成纯 NPU 路径。第四，图像窗口类指标需要单独建立算子级最小复现，从 reflect padding、grouped conv2d、窗口裁剪和方差/协方差逐步定位差异来源。

多卡方向建议先解决 HCCL `all_reduce` 的环境或后端问题，再回到 TorchMetrics 分布式同步。只要底层 NPU collective 仍失败，TorchMetrics 上层不会有可靠的多进程同步结论。依赖型指标则应在网络和镜像依赖允许后另建环境复测，特别是 `torchvision`、`torch_fidelity`、`transformers`、`torchaudio` 与 Ascend 运行栈的版本组合，避免把依赖安装问题和 NPU 算子亲和问题混在一起。
