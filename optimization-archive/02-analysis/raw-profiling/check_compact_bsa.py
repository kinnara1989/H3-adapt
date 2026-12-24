"""FP64 oracle for skipping padded Q/K/V without changing the softmax domain."""
import torch


def check(tile, regions):
    # Dense prefix and independent budgets per region. Dummy blocks excluded.
    prefix = 2
    n = prefix + sum(size for size, _ in regions)
    sizes = torch.randint(1, tile + 1, (n,))
    sizes[0] = tile
    sizes[1] = 1
    keep = torch.zeros(n, n, dtype=torch.bool)
    keep[:prefix] = True
    keep[:, :prefix] = True
    start = prefix
    for size, budget in regions:
        idx = torch.rand(n-prefix, size).topk(budget).indices
        keep[prefix:].scatter_(1, idx + start, True)
        start += size
    valid = (torch.arange(tile) < sizes[:, None]).flatten()
    q, k, v = torch.randn(3, n*tile, 128, dtype=torch.float64)
    for x in (q,k,v):
        x[~valid] = 0
    allowed = keep.repeat_interleave(tile, 0).repeat_interleave(tile, 1)
    logits = (q @ k.T / 128**.5).masked_fill(~allowed, -torch.inf)
    expected = (logits.softmax(-1) @ v)[valid]
    compact = (q[valid] @ k[valid].T / 128**.5).masked_fill(~allowed[valid][:,valid], -torch.inf)
    count = (keep.long() @ (tile-sizes)).repeat_interleave(sizes)
    # Each zero K contributes exp(0), and each zero V contributes no numerator.
    lse = torch.logaddexp(compact.logsumexp(-1), count.double().log())
    result = (compact - lse[:,None]).exp() @ v[valid]
    torch.testing.assert_close(lse, logits[valid].logsumexp(-1), atol=1e-12, rtol=0)
    torch.testing.assert_close(result, expected, atol=1e-12, rtol=0)
    naive = compact.softmax(-1) @ v[valid]
    print(f'{tile=} {regions=} max_abs={(result-expected).abs().max():.3g} naive={(naive-expected).abs().max():.3g}')


if __name__ == '__main__':
    torch.manual_seed(48)
    check(64, [(11,2)])
    check(128, [(11,2)])
    check(128, [(10,1),(11,2)])
