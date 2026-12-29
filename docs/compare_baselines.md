# 对比实验：提升是否只来自基础模型

原则：**固定骨干，只比增量**。所有方法用同一批裁块、同一增广流、同样的轮数和种子，只用 LEVIR 验证集选轮次与阈值。

代码：[backbones.py](../backbones.py)（骨干）、[baselines.py](../baselines.py)（对手）、[run_compare.py](../run_compare.py)（训练）、[summarize.py](../summarize.py)（汇总）、[test_baselines.py](../test_baselines.py)（检查）。

## 1　运行顺序

先设好 `CD_DATA`、`CD_DINO`、`CD_CACHE`，与原来相同。每条命令都能中断后原样续跑。

```bash
export CD_DEVICE=cuda CD_SMOKE=0 CD_SEEDS=0,1,2,3,4 CD_TILES=16 CD_EXTRA=gz=/data/CD_GZ
python test_state_cd.py && python test_baselines.py

# 第 1 步：先看方法本身是否成立。M2 赢不了 M2_rand 就停在这里
python run_state.py

# 第 2 步：同一份冻结特征，换方法
CD_METHODS=cos,probe,bswap,xattn,xattn_mix python run_compare.py

# 第 3 步：训练编码器的 DINOv2 方法，以及给它们加跨场景重组
CD_METHODS=lora,lora_mix python run_compare.py
CD_METHODS=cvit_s python run_compare.py
CD_METHODS=cvit_b,cvit_b_mix python run_compare.py

# 第 4 步：换骨干，每个都有不加与加两组
for b in dinov3 clip mae sup; do
  CD_BACKBONE=$b CD_BRANCHES=L0,L2,M0,M2,M2_rand python run_state.py
done

# 第 5 步：用 WHU 标签训练的上界。与瓦片数无关，每个骨干只需跑一次
for b in dinov2 dinov3 clip mae sup; do
  CD_BACKBONE=$b CD_METHODS=upper python run_compare.py
done

python summarize.py
```

16 张瓦片站得住，再把 `CD_TILES` 换成 4、64，最后设为 0 跑全量。

运行目录名包含代码哈希。改动或更新这些脚本后会另开新目录，不能接着旧目录续跑；旧版 `run_state.py` 已跑完的结果仍会被汇总读取。

不同方法可以分给不同显卡同时跑，前提是特征缓存已由第 1 步建好。

## 2　方法

| 名称 | 内容 | 可训练参数 | 训练设置 |
|---|---|---:|---|
| `cos` | 两期特征余弦差，不训练 | 0 | 无 |
| `probe` | 特征差上一个线性层 | 769 | 同 L0 |
| `bswap` | 第一轮的 B_swap，无 RGB 分支 | 91,617 | 同 L0 |
| `xattn` | [Robust SCD](https://arxiv.org/abs/2409.16850) 的双向交叉注意力 | 24.8M | Adam 1e-4，预热后余弦 |
| `lora` | DINOv2-B 的 qkv 加 LoRA，后接 L0 检测头 | 0.41M | [PeftCD](https://arxiv.org/abs/2509.09572) 的 r=8、α=32、3e-4 |
| `cvit_s` | [ChangeViT](https://arxiv.org/abs/2406.12847)-S，DINOv2-S，输入 256，16×16 网格 | 全部 | 官方 Adam 2e-4，poly |
| `cvit_b` | 同一结构，骨干、输入和网格与我们对齐 | 全部 | 同上 |
| `*_mix` | 上面任一可训练方法加跨场景重组 | 不变 | 不变 |
| `upper` | L0 检测头，用 WHU 官方训练区的标签训练 | 114,385 | 同 L0 |

`run_state.py` 新增 `M2_all`：跨场景配对一律当作变化。它的变化率恒为 1，没有可用的先验偏移，因此不做校正。

骨干 `CD_BACKBONE`：`dinov2`（默认）、`dinov3`、`clip`、`mae`、`sup`（ImageNet-21k 监督）。都是 ViT-B，都输出 32×32×768，检测头不改。

## 3　怎么读汇总

`summarize.py` 在输出目录写三张表。

| 文件 | 看什么 |
|---|---|
| `summary_methods.csv` | 各方法的均值与种子标准差 |
| `summary_deltas.csv` | 同种子、同裁块的配对差。`plug-in` 是同一检测器加与不加重组，`versus` 是 M2 减对手 |
| `summary_gap.csv` | 补上的差距 =（方法 − L0）÷（上界 − L0） |

- 主看 `AP` 与 `F1_source_threshold`。`F1` 及其区间固定用 0.5 阈值，对 `cos` 这类未校准的分数没有意义。
- 能支持“不只靠基础模型”的结果：各骨干的 `M2-L2` 或 `M0-L0` 都为正；`lora_mix-lora`、`cvit_b_mix-cvit_b` 为正；`M2-M2_rand`、`M2-M2_all` 为正。
- 只在 DINOv2 上为正，主张就要收窄到 DINOv2。M2 各档都不如 `lora`，方法有效的说法不成立。
- WHU 只作开发集。结论看 `CD_EXTRA` 里的新目标。

## 4　公平性与写论文时要交代的差别

- 对手都是按论文和公开设置重写的，不是官方代码。ChangeViT 官方代码是 CC BY-NC-SA 许可，本仓库没有复制它。投稿前建议用官方代码在 LEVIR 同域上核对一次。
- 所有方法统一用 BCE + Dice、批量 16、20 轮（少瓦片时每轮 200 步），不用各自的裁剪增广。官方 ChangeViT 训练 80K 步。
- `xattn` 用与我们相同的最后一层 token，原文默认用 query 特征、ViT-S、504 输入。
- `*_mix` 训练时用冻结 DINOv2-B 的特征判断状态，推理时不需要。所以 `cvit_s_mix` 训练时多用了一个 ViT-B，正文用 `cvit_b_mix`。
- 对手需要调学习率时用 `CD_LR=lora=1e-4`，会另存一份，汇总时按 LEVIR 验证 F1 自动取最好的一份。

## 5　资源

- 权重：离线时把 `{timm 名称}.safetensors` 放进 `CD_WEIGHTS` 目录，否则由 timm 下载。`cvit_*` 还需要 torchvision 的 ResNet-18。
- 磁盘：每个骨干全量特征约 114 GiB。16 张瓦片、5 个种子时，新骨干只提取用到的瓦片，约 53 GiB，上界另需约 16 GiB，`CD_EXTRA` 另计。空间不够会自动改为在线编码。
- 显存：`lora`、`cvit_b` 显存不够时加 `CD_CKPT=1`，用时间换显存。
