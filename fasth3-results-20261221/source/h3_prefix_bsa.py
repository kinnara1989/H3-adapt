"""Omni P2: partition query rows, keeping the complete original KV domain."""
import torch


def prefix_bsa(q, k, v, mask, prefix, logical, scale, precise, *, dense=None, sparse=None, paired=False):
    b, h, t, d = q.shape
    blocks = t // 128
    if (t % 128 or d != 128 or not 0 < prefix < logical <= blocks
            or blocks - logical not in (0, 1) or mask.shape != (b, h, blocks, blocks)
            or k.shape != q.shape or v.shape != q.shape):
        raise ValueError('invalid P2 tile128 geometry')
    if dense is None and not paired:
        import torch_npu
        dense = torch_npu.npu_fusion_attention
    if sparse is None:
        sparse = torch.ops.mindiesd.block_sparse_attention
    # Pair only identical dense rows. Leave an odd prefix row in the native tail.
    if paired:
        prefix -= prefix % 2
        if not prefix:
            raise ValueError('need two dense query blocks')
    split = prefix * 128
    # The final pair-pad KV block is excluded. Zero rows inside *logical*
    # blocks still contribute to the denominator, exactly as in native BSA.
    end = logical * 128
    if paired:
        head = sparse(query=q[:, :, :split].contiguous(), key=k, value=v,
                      block_sparse_mask=mask[:, :, :prefix:2].contiguous(),
                      block_shape=[256, 128], q_input_layout='BNSD', kv_input_layout='BNSD',
                      num_key_value_heads=h, scale_value=scale, inner_precise=precise)[0]
    else:
        head = dense(q[:, :, :split].contiguous(), k[:, :, :end].contiguous(),
                     v[:, :, :end].contiguous(), head_num=h, input_layout='BNSD',
                     scale=scale, pre_tockens=2147483647, next_tockens=2147483647,
                     keep_prob=1.0)[0]
    tail = sparse(query=q[:, :, split:].contiguous(), key=k, value=v,
                  block_sparse_mask=mask[:, :, prefix:].contiguous(),
                  block_shape=[128, 128], q_input_layout='BNSD', kv_input_layout='BNSD',
                  num_key_value_heads=h, scale_value=scale, inner_precise=precise)[0]
    return torch.cat((head, tail), dim=2)
