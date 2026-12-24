# EXP-20261218-02: V5 fused layout 及其他候选

## V5 fused layout
- 结果：改变 pool 归约浮点顺序，与旧参考存在约 3.8e-6 差异，会改变少数 top-k 边界选择。
- 影响：输出 MD5 与旧参考不同；img10 与旧参考 SSIM≈0.71/PSNR≈18.7dB。
- 结论：非 bitwise，清理阶段删除；默认生产不保留 V5。

## 同时期被否决/清理候选
- tile128 BSA pair-split：4 卡/Ref2VA 场景变慢（6 例均 -0.8%~-6.7%），拒绝。
- BF16 grouped matmul：比 dense 慢 1.49%，拒绝。
- 非对称 BSA `[128,64]`：数值一致但慢 5.79%，拒绝。
- `inner_precise=0`：比默认 4 慢且误差更大，保持 4。
- pair-reorder：端到端/BSA probe 慢 8–10%，未采用。
- TeaCache/DLO、NPUSHMEM AllToAll、BSA pair parallel：失败/超时/workspace 不足，拒绝。
