# TorchMetrics v1.4.2 NPU 部署报告

生成日期：2026-06-12

## 任务概述

本次部署任务是在 TorchMetrics v1.4.2 代码基础上，将项目同步到 Ascend NPU 服务器的目标容器内，建立可复用 Python 运行环境，并完成一轮以 NPU 功能可用性为主的复现验证。TorchMetrics 是 PyTorch 生态中的模型评估指标库，核心能力是把分类、回归、检索、分割、图像、音频、文本、聚类、检测等评估指标封装为可组合的 `Metric` 对象，并支持状态累计、`compute`、`MetricCollection` 和多种 wrapper。

版本锚点为 tag `v1.4.2`，commit 为 `cd9fa1db547ad27164231eae1c8ce149f4e80dc7`。所有复现操作均在目标容器内完成；容器镜像为 `quay.io/ascend/cann:9.0.0-950-openeuler24.03-py3.12-devel`，使用独立 Python 3.12 虚拟环境安装项目与测试依赖。

硬件环境为 8 张 Ascend950PR，`npu-smi` 版本 `25.7.rc1`，单卡 HBM 约 114688 MB。本次按任务约束只使用物理 NPU `4,5,6,7`，运行时通过 `ASCEND_RT_VISIBLE_DEVICES=4,5,6,7` 隔离设备；隔离后进程内可见 `npu:0..3`，分别映射到物理后四张卡。复现过程中只管理本任务启动的进程，没有清理其他任务进程；测试结束后 `npu-smi info` 未发现残留进程。

## 部署过程

代码通过文件同步工具同步到远端工作目录，并在容器内确认 tag 与 commit 一致。同步时排除了 `__pycache__`、`.pytest_cache`、`.mypy_cache`、`.ruff_cache` 等本地缓存目录，远端以 commit 和 tag 作为复现依据。

依赖安装采用 Python 3.12.13 虚拟环境。当前 Ascend 950 / CANN 9.0.0 运行栈使用 `torch 2.10.0+cpu` 与 `torch-npu 2.10.0`，而 TorchMetrics v1.4.2 的发布依赖声明为 `torch >=1.10.0, <2.5.0`。为避免 pip 按旧依赖上限降级 PyTorch，本次以 `--no-deps --no-build-isolation` 安装 TorchMetrics，并将 `setuptools` 固定在 `<81`，解决 v1.4.2 安装路径中对 `pkg_resources` 的兼容要求。

最终关键包版本如下：

| 组件 | 版本 |
| --- | --- |
| Python | 3.12.13 |
| torch | 2.10.0+cpu |
| torch-npu | 2.10.0 |
| torchmetrics | 1.4.2 |
| numpy | 2.4.6 |
| pytest | 8.4.2 |
| lightning-utilities | 0.11.9 |
| PyYAML | 6.0.3 |
| setuptools | 80.10.2 |

环境验证结果为 `torch.npu.is_available() == True`。在设置 `ASCEND_RT_VISIBLE_DEVICES=4,5,6,7` 后，`torch.npu.device_count()` 返回 4，符合只使用后四张卡的要求。基础 smoke 中，`BinaryAccuracy` 在 `npu:0` 上完成计算并返回 `0.75`。

## 功能验证结果

本次验证不是只跑最小 smoke，而是按 TorchMetrics 的实际能力面做了分层测试：先跑 upstream 基础单测确认 Metric 框架可用，再做 CPU/NPU parity，对同一输入分别在 CPU 与 NPU 上运行并比对输出；最后用后四张卡分别跑代表性指标，确认设备隔离后的逐卡执行能力。

upstream 基础单测选择了 Metric 基类、状态注册、重置、计算、warning 行为和 `MetricCollection` 相关用例，结果为 `7 passed, 17 warnings in 0.25s`。这些用例确认了项目基础抽象在当前 Python 与依赖环境下可运行。

NPU 功能验证覆盖结果如下：

| 能力范围 | 实测结果 |
| --- | --- |
| 分类指标 | Accuracy、Precision、Recall、F1/FBeta、Specificity、Jaccard、Matthews、CohenKappa、Hamming、ConfusionMatrix、StatScores、AUROC、AveragePrecision、ROC、PR curve、Calibration、ExactMatch、Dice、Hinge、fairness、ranking、固定 precision/recall/sensitivity/specificity 等路径均通过，累计 67 个分类用例通过。 |
| 回归指标 | MSE、MAE、R2、Pearson、Spearman、Kendall、Concordance、ExplainedVariance、LogCosh、MSLE、MAPE、SMAPE、WMAPE、RSE、Cosine、Minkowski、KL、Tweedie、CSI 均通过，累计 19 个用例通过。 |
| 检索指标 | Precision、Recall、MAP、MRR、NDCG、HitRate、FallOut、RPrecision、AUROC、PrecisionRecallCurve、RecallAtFixedPrecision 均通过，累计 11 个用例通过。 |
| 分割指标 | MeanIoU 与 GeneralizedDiceScore 通过，覆盖全局与 per-class 配置，共 3 个用例通过。 |
| 文本指标 | BLEU、CHRF、SacreBLEU、CER、WER、MER、WIL、WIP、EditDistance、ExtendedEditDistance、TER、ROUGE、SQuAD、Perplexity 均通过。字符串类指标主要验证状态迁移与一致性，Perplexity 覆盖 NPU tensor/logit 路径。 |
| 检测指标 | PanopticQuality 与 ModifiedPanopticQuality 通过；IoU/GIoU/CIoU/DIoU/mAP 受 `torchvision`、`pycocotools` 或 `faster_coco_eval` 依赖限制，在当前环境未进入运行。 |
| 音频指标 | SNR、SI-SNR、SI-SDR、Complex SI-SNR、SA-SDR、PIT 通过；SDR 的 `torch.linalg.solve` 路径触发 CPU fallback 且出现数值差异。PESQ、STOI、SRMR 受 `pesq`、`pystoi`、`gammatone`、`torchaudio` 等依赖限制。 |
| 图像指标 | PSNR、PSNRB、ERGAS、RASE、RMSE-SW、SAM、TotalVariation 通过；SSIM、MS-SSIM、UQI、VIF、SpatialCorrelation、D_lambda、D_s、QNR 出现 CPU/NPU 数值差异。FID、KID、Inception、MIFID、LPIPS、PPL 受 `torch_fidelity` 或 `torchvision` 依赖限制。 |
| nominal 与 clustering | CramersV、PearsonsContingencyCoefficient、TschuprowsT、FleissKappa 通过，TheilsU 被 NPU `nansum` 阻塞。聚类中 AMI、ARI、CH、Completeness、DB、Dunn、Homogeneity、MI、Rand、VMeasure 通过；FowlkesMallows 与 NMI 存在 CPU 常量和 NPU tensor 混用问题。 |
| 聚合与包装能力 | Mean/Sum/Max/Min/Cat、RunningMean、RunningSum、MetricCollection、Classwise、MinMax、Running、Multioutput、Multitask、MetricTracker、BootStrapper、FeatureShare 均通过，说明 Metric 状态迁移、组合与 wrapper 计算可以在 NPU 上工作。 |
| 多卡代表性执行 | 在可见 `npu:0..3` 上分别运行 BinaryAUROC、MulticlassF1、Spearman、NDCG、MeanIoU、PSNR、SI-SNR，四张卡结果一致。 |
| HCCL 分布式同步 | `torchrun` 两进程可以初始化 HCCL 进程组，但 NPU tensor `all_reduce` 在 `HCCLUtils.cpp:140` 报错，error code `4`。因此当前部署环境未完成 TorchMetrics 分布式状态同步验证。 |

复现过程中观察到几类重要 warning：整型 `ArgSort` 会在 AiCPU 上执行，double dtype 会被提示转换为 float，`aten::_linalg_solve_ex.result` 在 NPU 后端不支持并 fallback 到 CPU，`aten::lgamma.out` 也存在 CPU fallback。这些不都导致功能失败，但会影响是否能把某些指标视为纯 NPU 路径。

## 部署结论

TorchMetrics v1.4.2 已在 Ascend NPU 容器内完成部署，后四张 Ascend950PR 的设备隔离、单卡基础运行、主干指标 CPU/NPU parity、四卡代表性执行均已验证。分类、回归、检索、分割、文本基础指标、聚合与 wrapper 是当前部署中最稳定的部分，可以作为后续 NPU 复现和适配工作的基础。

当前不建议直接宣称全量指标已经完成 NPU 亲和。主要限制集中在图像局部窗口统计、SDR 线性求解、TheilsU 的 `nansum`、少量 clustering 实现的设备混用、HCCL collective，以及若干需要额外依赖或模型权重的检测、图像、多模态、音频指标。对应原因已在亲和性分析文档中按算子和实现路径展开。
