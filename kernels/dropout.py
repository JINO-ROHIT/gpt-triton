import torch
import triton
import triton.language as tl

DEVICE = torch.device(f'cuda:{torch.cuda.current_device()}')

@triton.jit
def _seeded_dropout(
    x_ptr,
    output_ptr,
    n_elements,
    p, 
    seed, 
    BLOCK_SIZE: tl.constexpr,
    VEC_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    start_idx = pid * BLOCK_SIZE
    offsets = start_idx + tl.arange(0, BLOCK_SIZE)
    
    # Vectorized load/store
    for i in range(0, BLOCK_SIZE, VEC_SIZE):
        vec_offsets = offsets + i
        mask = vec_offsets < n_elements
        
        if tl.reduce(mask, axis=0) > 0: 
            x_vec = tl.load(x_ptr + vec_offsets, mask=mask, other=0.0)
            random_vec = tl.rand(seed, vec_offsets)
            keep_vec = random_vec > p
            scale = tl.where(p < 1.0, 1.0 / (1.0 - p), 1.0)
            output_vec = tl.where(keep_vec, x_vec * scale, 0.0)
            tl.store(output_ptr + vec_offsets, output_vec, mask=mask)

def dropout(x, p, seed):
    output = torch.empty_like(x)
    assert x.is_contiguous()
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    _seeded_dropout[grid](x, output, n_elements, p, seed, BLOCK_SIZE = 1024)
    return output

# x = torch.randn(size=(8, ), device=DEVICE)
# output1 = dropout(x, p=0.5, seed=123)
# output2 = dropout(x, p=0.5, seed=123)
# output3 = dropout(x, p=0.5, seed=512)
# print(x, output1, output2, output3, sep="\n")