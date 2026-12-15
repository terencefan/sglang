import triton
import triton.language as tl


@triton.jit
def _write_sorted(
    idx,
    lens,
    slots,
    pages,
    raw,
    idx_stride: tl.constexpr,
    slot_stride: tl.constexpr,
    page_stride: tl.constexpr,
    raw_stride: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    RAW: tl.constexpr,
    req,
    R: tl.constexpr,
    L: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    selected = tl.load(idx + row * idx_stride + col, col < K, other=2147483647).to(
        tl.int32
    )
    selected = tl.sort(selected)
    valid = (col < K) & (selected < tl.load(lens + row))
    if R:
        valid = valid & (selected >= 0) & (selected < L)
        rid = tl.load(req + row).to(tl.int64)
        token = tl.load(slots + rid * slot_stride + selected * R, valid, other=0)
        page = tl.where(valid, token.to(tl.int64) // R, -1)
    else:
        page = tl.load(slots + row * slot_stride + selected, valid, other=-1)
    tl.store(pages + row * page_stride + col, page, col < K)
    if RAW:
        tl.store(raw + row * raw_stride + col, tl.where(valid, selected, -1), col < K)


def write_sorted(idx, lens, slots, pages, raw, req=None, ratio=0, length=0):
    rows, k = idx.shape
    if rows and k:
        _write_sorted[(rows,)](
            idx,
            lens,
            slots,
            pages,
            raw if raw is not None else pages,
            idx.stride(0),
            slots.stride(0),
            pages.stride(0),
            raw.stride(0) if raw is not None else 0,
            k,
            triton.next_power_of_2(k),
            raw is not None,
            req.contiguous() if ratio else idx,
            ratio,
            length,
        )
