# Troubleshooting

## 启动阶段失败
1. 检查服务进程、NPU 占用：`npu-smi info`、`ps`。
2. 8 卡 DLO 失败 `aclrtMallocHostWithCfg 207001`：
   - 检查 `ulimit -l`（容器默认可能 64MB）；
   - `ulimit -Hl unlimited; ulimit -l unlimited` 或以 `--ulimit memlock=-1:-1` 重建容器；
   - 这不是普通 RAM OOM。
3. QTrim 导入/加载失败：确认 `diffusion/attention/ops/lib/{queue.so,trim.so}` 存在、可执行、与 A5/CANN 匹配。
4. LightVAE 未生效：确认使用原生 `--additional-config '{"lightvae_decoder_path":"..."}'`，且路径存在。

## 性能/阶段异常
- 先区分 default/fastest，检查日志是否出现 MXFP8/LightVAE/LOSSY/Tile/Head-chunk 自动路径。
- 检查 warmup/cache 是否影响 encode_prompt/media；比较时固定请求参数与 warmup。
- 8 卡与 4 卡并行参数不同：`--num-gpus/--usp/--text-encoder-tp-size/--vae-patch-parallel-size` 必须与卡数一致。

## 输出/精度问题
- 确认默认档是否误开 `H3_LOSSY_OPT=1` 或 LightVAE/MXFP8。
- 检查 MD5/ffprobe/SSIM/PSNR 与参考；V5/stack_tiling/LightVAE 本来非 bitwise。
- 运行 `ffprobe` 检查分辨率/fps/帧数/音轨；请求帧数遵循 17n+5 对齐。

## 清理与归档
- 清理/迁移后如果旧脚本设置 `FASTH3_*` 不再生效：改用原生 CLI 或 `H3_LOSSY_OPT`。
- 归档前按 `ARCHIVE_SPEC.md` 的验收清单与模板检查 manifest、校验和与脱敏。
