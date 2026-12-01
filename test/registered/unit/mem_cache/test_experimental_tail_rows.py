import pytest
import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.mem_cache.experimental_tail_rows import (
    restore_packed_rows,
    snapshot_packed_rows,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize("layout", [KVLayout.V4, KVLayout.V41, KVLayout.V41_FP4_NEW])
def test_partial_rows_cross_page_geometry_and_preserve_unowned_bytes(layout):
    srcpage, dstpage = 128, 256
    src = (
        torch.arange(3 * layout.page_bytes(srcpage), dtype=torch.int64)
        .to(torch.uint8)
        .reshape(3, -1)
    )
    dst = torch.full((3, layout.page_bytes(dstpage)), 193, dtype=torch.uint8)
    positions = tuple(range(867, 995))
    sl = torch.arange(121, 249, dtype=torch.int64)
    dl = torch.arange(381, 509, dtype=torch.int64)
    snap = snapshot_packed_rows(
        src, sl, positions=positions, frontier=995, page_size=srcpage, layout=layout
    )
    before = dst.clone()
    restore_packed_rows(
        snap,
        dst,
        dl,
        positions=positions,
        frontier=995,
        page_size=dstpage,
        layout=layout,
    )
    # Independent scalar reference checks payload/scales and all untouched padding.
    for s, d in zip(sl.tolist(), dl.tolist()):
        for width, sbase, dbase in (
            (layout.data_bytes, 0, 0),
            (
                layout.scale_bytes,
                srcpage * layout.data_bytes,
                dstpage * layout.data_bytes,
            ),
        ):
            if layout.is_interleaved:
                width, sbase, dbase = layout.bytes_per_token, 0, 0
            before[
                d // dstpage,
                dbase + d % dstpage * width : dbase + (d % dstpage + 1) * width,
            ] = src[
                s // srcpage,
                sbase + s % srcpage * width : sbase + (s % srcpage + 1) * width,
            ]
            if layout.is_interleaved:
                break
    assert torch.equal(dst, before)
    src.zero_()
    assert any(snap.data)


def test_rejected_positions_duplicate_rows_and_wrong_frontier_fail():
    data = torch.zeros((2, KVLayout.V4.page_bytes(256)), dtype=torch.uint8)
    for locations, positions in [
        (torch.tensor([0, 0]), (993, 994)),
        (torch.tensor([0, 1]), (994, 995)),
        (torch.tensor([-1, 0]), (993, 994)),
    ]:
        with pytest.raises(ValueError):
            snapshot_packed_rows(
                data, locations, positions=positions, frontier=995, page_size=256
            )
    snap = snapshot_packed_rows(
        data, torch.tensor([0]), positions=(994,), frontier=995, page_size=256
    )
    with pytest.raises(ValueError):
        restore_packed_rows(
            snap, data, torch.tensor([1]), positions=(994,), frontier=996, page_size=256
        )


if __name__ == "__main__":
    import sys

    import pytest

    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
