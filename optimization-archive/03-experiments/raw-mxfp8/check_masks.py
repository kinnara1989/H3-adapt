import os, sys
from pathlib import Path
assert os.environ['ASCEND_RT_VISIBLE_DEVICES'] == '4'
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'optimizations'))
import torch, torch_npu, bsa_pair
torch.npu.set_device(0)
for path in sorted((root.parent / 'bsa_op_dev/real_masks').glob('mask*.pt')):
    x = torch.load(path, map_location='cpu', weights_only=True).npu().contiguous()
    for m in (x, x[:, :, :676, :676].contiguous()):
        ref = bsa_pair.build_pair_masks(m)
        got = bsa_pair.build_pair_masks_triton(m)
        eq = [torch.equal(a,b) for a,b in zip(ref,got)]
        print(path.name, m.shape[-1], eq, 'empty', ref[-1].sum().item(), flush=True)
        assert all(eq)
