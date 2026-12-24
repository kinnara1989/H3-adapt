# CASE-05：MXFP8 精度/质量与消融实验

## 1. 目标
在不改变默认 BF16 路径的前提下，评估 transformer MXFP8 作为可选极速路径的收益、质量和稳定性。

## 2. 主要结果

![mxfp8 omni dit](../figures/mxfp8_omni_dit.svg)

### Omni 5s Ref2VA（8 steps / tile128 / sparsity0.9 / P2 multi-region）
| 路径 | DiT (s) | 总耗时 (s) | 峰值 MB | SSIM All | PSNR |
|---|---:|---:|---:|---:|---:|
| BF16 control | 50.916 | 68.179 | 35494 | 1.0 | inf |
| MXFP8 | 42.178 | 61.207 | 38734 | 0.698208 | 18.4086 dB |

- DiT **-17.16%**；峰值显存 +3.24GB；质量存在明显差异，必须人工/业务验收，不能当默认。
- 视觉对比：

![MXFP8-01 vs BF16](../figures/mxfp8_01_compare.jpg)

![MXFP8 Omni frames](../figures/mxfp8_omni_frames.jpg)

### V1 362f MXFP8 消融（4 卡 4–7）
| 实验 | 配置 | DiT 中位 | 质量 | 结论 |
|---|---|---:|---|---|
| BF16-A10 | BF16 全量 | 28.7457s | 参考 | 参考 |
| MXFP8-01 | 全量 MXFP8 | 23.2684s | SSIM 0.7079 / PSNR 17.46dB | 可选极速路径 |
| MXFP8-02 | 仅 MLP 100 层 | 25.9648s | SSIM 0.7166 / PSNR 17.96dB | 选择性量化收益/质量不明显 |
| MXFP8-03 | + DLO resident 50 | 24.9370s | 同 01 MD5 | 更慢，不采用 |
| MXFP8-04 | 跨请求 resident | 23.2459s | 同 01 MD5 | 0.1% 收益、~80GB 显存，不采用 |
| MXFP8-05 | + BSA pair-split | 23.4775s | 同 01 MD5 | 慢 0.9%，拒绝 |
| MXFP8-06 | pair parallel stream | 失败 | AICore timeout | 拒绝 |
| MXFP8-07 | NPUSHMEM A2A | 失败 | shmem malloc 失败 | 拒绝 |
| MXFP8-09/10 | TeaCache | 失败 | DLO/layout metadata 冲突 | 拒绝 |

## 3. 清理后的生产方式

**Before（清理前）**：
```bash
export FASTH3_TRANSFORMER_MXFP8=1
export FASTH3_QUANT_CONFIG='{"transformer":{"method":"mxfp8"}}'
export FASTH3_FUSED_MXFP8_FFN=1
export FASTH3_SHARE_ACT_QUANT=1
```

**After**：
```bash
--diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}'
```
```python
# minimax_h3_blocks.py：按 quant_method 自动检测
def _is_mxfp8_method(method) -> bool:
    ...
if _is_mxfp8_method(qm) and _is_mxfp8_method(gm):
    # shared activation quant
...
self._fused_mxfp8_ffn = (
    _is_mxfp8_method(self.fc1.quant_method)
    and _is_mxfp8_method(self.fc2.quant_method)
)
```
- BF16 不传 quant config → 自动关闭 MXFP8 路径；
- MXFP8 时自动尝试 fused FFN + shared activation quant，异常回退普通线性路径；
- 最终极速档：MXFP8 + LightVAE + `H3_LOSSY_OPT=1`；默认档保持 BF16 + official VAE。

## 4. 证据
- `03-experiments/raw-mxfp8/`（脚本、日志、指标、对比图）
- `02-analysis/source-reports/mxfp8_experiments.md`
- `03-experiments/EXP-20261218-01-mxfp8-omni.md`、`EXP-20261217-04-mxfp8-ablation.md`
