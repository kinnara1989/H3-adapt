"""CPU contract test for arbitrary pair packing used by BSA pair reorder."""
import torch

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "profiling_20261216"))
from optimizations.bsa_pair import pair_block_permutation, reorder_pair_inputs


def main():
    B, H, QB, KB, D = 1, 2, 8, 11, 4
    pairs = [(2, 7), (0, 5), (3, 6), (1, 4)]
    q = torch.arange(B * H * QB * 64 * D).reshape(B, H, QB * 64, D)
    mask = torch.arange(B * H * QB * KB).reshape(B, H, QB, KB).to(torch.int8)
    pq, pm, inv = reorder_pair_inputs(q, mask, pairs)
    restored = pq.index_select(-2, inv)
    assert torch.equal(restored, q)
    expected_rows = torch.tensor([2, 7, 0, 5, 3, 6, 1, 4])
    assert torch.equal(pm, mask.index_select(2, expected_rows))
    perm, inverse, token_perm, token_inverse = pair_block_permutation(pairs, 64)
    assert torch.equal(perm, expected_rows)
    assert torch.equal(inverse[perm], torch.arange(QB))
    assert torch.equal(token_inverse[token_perm], torch.arange(QB * 64))
    print("pair_reorder_contract=PASS", flush=True)


if __name__ == "__main__":
    main()
