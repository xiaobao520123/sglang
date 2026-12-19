"""SGLANG_VLM_HOST_CACHE_SIZE_MB: the multimodal embedding cache's pinned host tier.

Every comparison is bitwise (torch.equal on uint8 views), never allclose.

    python -m pytest test/registered/unit/mem_cache/test_mm_embedding_host_tier.py -v
"""

import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.managers import mm_schedule
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.mem_cache.multimodal_cache import (
    EmbeddingResult,
    MultiModalStaticCache,
    _HostTier,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# Odd sizes, 1-D / 2-D / 3-D, one element, a wide row, an int dtype.
CASES = [
    ((7, 13), torch.bfloat16),
    ((1, 1), torch.float16),
    ((3, 5, 2), torch.float32),
    ((129, 4608), torch.bfloat16),
    ((1001,), torch.float16),
    ((2, 3, 7), torch.int32),
]


def _emb(shape, dtype, seed: int) -> EmbeddingResult:
    g = torch.Generator().manual_seed(seed)
    if dtype.is_floating_point:
        t = torch.randn(shape, generator=g).to(dtype)
    else:
        t = torch.randint(-(2**20), 2**20, shape, generator=g, dtype=dtype)
    return EmbeddingResult(embedding=t.cuda())


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _ring_copy(tier: _HostTier, key) -> torch.Tensor:
    start, n = tier.index[key][:2]
    return tier.buf[start : start + n]


def test_off_by_default():
    assert MultiModalStaticCache(1 << 20).host_tier is None
    assert MultiModalStaticCache(1 << 20, 0).host_tier is None
    assert MultiModalStaticCache(0, 0).host_tier is None
    pure_host = MultiModalStaticCache(0, 4096)
    assert pure_host.host_tier is not None
    assert pure_host.host_tier.buf.numel() == 4096
    cache = MultiModalStaticCache(1 << 20, 4096)
    assert cache.host_tier.buf.numel() == 4096


@cuda
def test_spill_leaves_the_device_lru_unchanged_and_copies_bitwise():
    embs = [(i, _emb(s, d, i)) for i, (s, d) in enumerate(CASES * 3)]
    max_size = 2 * 129 * 4608 * 2 + 4096
    off = MultiModalStaticCache(max_size)
    on = MultiModalStaticCache(max_size, 64 << 20)
    for key, e in embs:
        assert off.set(key, e) == on.set(key, e)
        assert list(off.mm_cache) == list(on.mm_cache)
        assert off.current_size == on.current_size
        for k in (0, key - 1):
            if k in off.mm_cache:  # a hit: same entry, same LRU move
                assert off.get_single(k) is on.get_single(k)
    torch.cuda.synchronize()
    evicted = [k for k, _ in embs if k not in on.mm_cache]
    assert evicted and sorted(on.host_tier.index) == evicted
    for key, e in embs:
        if key in on.host_tier.index:
            assert torch.equal(_ring_copy(on.host_tier, key), _bytes(e.embedding))


@cuda
def test_ring_wraps_and_overwrites_the_oldest_copies():
    tier = _HostTier(4096)
    embs = {k: _emb((750,), torch.float16, k) for k in range(5)}  # 1500 B each
    for k in range(4):
        tier.spill(k, embs[k])
    # Offsets: 0 at 0, 1 at 1536; 2 wraps to 0 (drops 0); 3 at 1536 (drops 1).
    assert [(k, tier.index[k][0]) for k in tier.index] == [(2, 0), (3, 1536)]
    tier.spill(3, embs[4])  # a re-spilled key replaces its old copy: wraps, drops 2
    torch.cuda.synchronize()
    assert [(k, tier.index[k][0]) for k in tier.index] == [(3, 0)]
    assert torch.equal(_ring_copy(tier, 3), _bytes(embs[4].embedding))


@cuda
def test_spill_waits_for_the_callers_stream():
    cache = MultiModalStaticCache(4096, 1 << 20)
    e = _emb((1024,), torch.float32, 0)  # 4096 B: the next set evicts it
    cache.set(0, e)
    torch.cuda._sleep(100_000_000)  # the last write below is still queued at the spill
    e.embedding.fill_(3.0)
    cache.set(1, _emb((1024,), torch.float32, 1))
    torch.cuda.synchronize()
    filled = _bytes(torch.full((1024,), 3.0))
    assert torch.equal(_ring_copy(cache.host_tier, 0), filled)


@dataclass(kw_only=True)
class _TaggedResult(EmbeddingResult):
    tag: int = 0


_SPECIAL_BITS = {
    torch.float32: (
        torch.uint32,
        (
            0,
            0x80000000,
            0x00000001,
            0x80000001,
            0x7F800000,
            0xFF800000,
            0x7FC00101,
            0xFFC00203,
        ),
    ),
    torch.float16: (
        torch.uint16,
        (0, 0x8000, 0x0001, 0x8001, 0x7C00, 0xFC00, 0x7E01, 0xFE23),
    ),
    torch.bfloat16: (
        torch.uint16,
        (0, 0x8000, 0x0001, 0x8001, 0x7F80, 0xFF80, 0x7FC1, 0xFFE3),
    ),
}


@cuda
@pytest.mark.parametrize("dtype", _SPECIAL_BITS)
def test_one_eviction_batch_copies_only_eligible_special_values(dtype):
    storage_type, words = _SPECIAL_BITS[dtype]
    bits = torch.tensor(words, dtype=storage_type)
    values = bits.view(dtype).cuda()
    plain = EmbeddingResult(embedding=values)
    tagged = _TaggedResult(embedding=values.clone())
    size = 2 * values.numel() * values.element_size()
    replacement = EmbeddingResult(
        embedding=torch.empty(2 * values.numel(), dtype=dtype, device=values.device)
    )
    off = MultiModalStaticCache(size)
    on = MultiModalStaticCache(size, 4096)

    for cache in (off, on):
        assert cache.set("plain", plain)
        assert cache.set("tagged", tagged)
        assert cache.set("replacement", replacement)
        assert list(cache.mm_cache) == ["replacement"]

    torch.cuda.synchronize()
    assert list(on.host_tier.index) == ["plain"]
    assert torch.equal(_ring_copy(on.host_tier, "plain"), bits.view(torch.uint8))


@cuda
def test_spill_skips_what_it_cannot_copy_whole():
    tier = _HostTier(4096)
    tier.spill("subclass", _TaggedResult(embedding=torch.ones(4, device="cuda")))
    tier.spill("cpu", EmbeddingResult(embedding=torch.ones(4)))
    tier.spill("too_big", EmbeddingResult(embedding=torch.ones(2048, device="cuda")))
    tier.spill("empty", EmbeddingResult(embedding=torch.ones(0, device="cuda")))
    tier.spill("strided", EmbeddingResult(embedding=torch.ones(8, 4, device="cuda").T))
    assert not tier.index


@cuda
def test_pure_host_write_through_prefetch_bitwise_equal_and_zero_leak():
    cache = MultiModalStaticCache(max_size=0, host_size=64 << 20)
    embs = [(i, _emb(s, d, 100 + i)) for i, (s, d) in enumerate(CASES)]
    expected_bytes = {k: _bytes(e.embedding) for k, e in embs}

    for key, e in embs:
        assert cache.set(key, e)
    assert cache.current_size == 0
    assert len(cache.mm_cache) == 0
    assert len(cache.host_tier.index) == len(CASES)
    assert len(cache) == len(CASES)
    assert cache.host_spills == len(CASES)

    # Free source GPU tensors so reads must come strictly from pinned host memory.
    del embs
    torch.cuda.synchronize()
    baseline_alloc = torch.cuda.memory_allocated()

    # 1. On-demand get_single readback
    for key, (shape, dtype) in enumerate(CASES):
        res = cache.get_single(key)
        assert res is not None
        assert res.embedding.is_cuda
        assert res.embedding.shape == shape
        assert res.embedding.dtype == dtype
        assert torch.equal(_bytes(res.embedding), expected_bytes[key])
        del res

    # 2. Async prefetch + consume readback
    prefetched = cache.prefetch_keys(range(len(CASES)), device=torch.device("cuda"))
    assert prefetched == len(CASES)
    for key, (shape, dtype) in enumerate(CASES):
        handle = cache.acquire_host_async(key, device=torch.device("cuda"))
        assert handle is not None
        t = handle.wait()
        assert t.is_cuda and t.shape == shape and t.dtype == dtype
        assert torch.equal(_bytes(t), expected_bytes[key])
        del t, handle
    assert cache.host_prefetch_hits == len(CASES)
    assert cache.host_hits == 2 * len(CASES)
    assert cache.device_hits == 0

    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == baseline_alloc


@cuda
def test_two_tier_eviction_and_oversized_write_through():
    # Each entry is 4096 B; GPU L1 holds 2 entries, Host L2 holds many.
    cache = MultiModalStaticCache(max_size=8192, host_size=1 << 20)
    embs = {k: _emb((1024,), torch.float32, 200 + k) for k in range(5)}
    for k in range(5):
        assert cache.set(k, embs[k])

    assert list(cache.mm_cache) == [3, 4]
    assert list(cache.host_tier.index) == [0, 1, 2]

    # GPU L1 hit does not touch host tier.
    hit_l1 = cache.get_single(3)
    assert hit_l1 is embs[3]
    assert cache.device_hits == 1
    assert cache.host_hits == 0

    # Host L2 hit returns bitwise-equal tensor without churning GPU L1.
    hit_l2 = cache.get_single(0)
    assert hit_l2 is not None
    assert torch.equal(_bytes(hit_l2.embedding), _bytes(embs[0].embedding))
    assert list(cache.mm_cache) == [4, 3]
    assert cache.host_hits == 1

    # Entry larger than GPU L1 writes through directly to Host L2 without evicting GPU L1.
    big = _emb((4096,), torch.float32, 999)  # 16384 B > 8192 B
    assert cache.set("big", big)
    assert list(cache.mm_cache) == [4, 3]
    assert "big" in cache.host_tier.index
    loaded_big = cache.get_single("big")
    assert loaded_big is not None
    assert torch.equal(_bytes(loaded_big.embedding), _bytes(big.embedding))


@cuda
def test_ring_overwrite_and_clear_do_not_corrupt_inflight_h2d_prefetch():
    # Ring fits exactly two 4096-byte entries, forcing constant wraparound overwrites.
    cache = MultiModalStaticCache(max_size=0, host_size=8192)
    device = torch.device("cuda")

    for step in range(8):
        orig = _emb((1024,), torch.float32, 300 + step)
        orig_bytes = _bytes(orig.embedding)
        assert cache.set("target", orig)
        del orig

        # Ensure h2d_stream exists, then delay it so the H2D read stays in flight
        # while subsequent spills wrap and overwrite offset 0.
        if cache.host_tier.h2d_stream is None:
            cache.host_tier.h2d_stream = torch.cuda.Stream(device)
        with torch.cuda.stream(cache.host_tier.h2d_stream):
            torch.cuda._sleep(50_000_000)

        assert cache.prefetch_keys(["target"], device=device) == 1
        handle = cache.acquire_host_async("target", device=device)
        assert handle is not None

        if step % 2 == 0:
            # Wrap around the ring and overwrite every byte with new data.
            for j in range(3):
                filler = EmbeddingResult(
                    embedding=torch.full(
                        (1024,), float(1000 + step * 10 + j), device=device
                    )
                )
                assert cache.set(f"fill_{step}_{j}", filler)
        else:
            # Clear resets head to 0 and immediately overwrites [0, 4096).
            cache.clear()
            assert len(cache) == 0
            assert cache.host_tier.head == 0
            overwrite = EmbeddingResult(
                embedding=torch.full((1024,), -999.0, device=device)
            )
            assert cache.set(f"post_clear_{step}", overwrite)

        loaded = handle.wait()
        torch.cuda.synchronize()
        assert torch.equal(_bytes(loaded), orig_bytes)


@cuda
def test_clear_and_free_invalidate_host_tier_and_prefetched():
    cache = MultiModalStaticCache(max_size=0, host_size=1 << 20)
    e0 = _emb((64, 32), torch.bfloat16, 400)
    e1 = _emb((64, 32), torch.bfloat16, 401)
    assert cache.set("k0", e0)
    assert cache.set("k1", e1)
    assert cache.prefetch_keys(["k0", "k1"]) == 2

    assert cache.free("k0")
    assert not cache.has("k0")
    assert cache.get_single("k0") is None
    assert cache.has("k1")

    cache.clear()
    assert len(cache) == 0
    assert not cache.has_entries()
    assert cache.get_single("k1") is None

    # Cache remains usable after clear.
    e2 = _emb((64, 32), torch.bfloat16, 402)
    assert cache.set("k1", e2)
    loaded = cache.get_single("k1")
    assert loaded is not None
    assert torch.equal(_bytes(loaded.embedding), _bytes(e2.embedding))


@cuda
def test_mm_schedule_pure_host_prefetch_chunk_hold_and_flush():
    override = get_context().override_server_args(tp_size=1)
    override.install()
    device = torch.device("cuda")
    hidden = 64
    mm_schedule.init_mm_embedding_cache(max_size=0, host_size=16 << 20)
    mm_schedule.drop_held_video_tails()

    def _cuda_item(seed: int, start: int, tokens: int) -> MultimodalDataItem:
        return MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=7000 + seed,
            feature=torch.zeros(1, device=device),
            offsets=[(start, start + tokens - 1)],
        )

    def _encode_cuda(items):
        parts = []
        for item in items:
            s, e = item.offsets[0]
            g = torch.Generator().manual_seed(item.hash)
            parts.append(
                torch.randn((e - s + 1, hidden), generator=g, dtype=torch.float32)
                .to(torch.bfloat16)
                .to(device)
            )
        return torch.cat(parts, dim=0)

    try:
        with get_parallel().override(
            attn_tp_rank=0, attn_tp_size=1, tp_size=1, pp_rank=0, pp_size=1
        ):
            encoder = Mock(side_effect=_encode_cuda)

            # Request 1: img1 spans 3 prefill chunks (tokens 2..13, chunks of 6).
            img1 = _cuda_item(1, start=2, tokens=12)
            expected1 = _encode_cuda([img1])
            req1_chunks = []
            for pref, seq in [(0, 6), (6, 6), (12, 6)]:
                out, _ = mm_schedule._get_chunked_prefill_embedding(
                    encoder,
                    [img1],
                    [0, 1],
                    [pref],
                    [seq],
                    [list(img1.offsets)],
                    torch.zeros(seq, dtype=torch.long, device=device),
                    owner_rids=["req1"],
                )
                req1_chunks.append(out)
            # Encoded once on chunk 1; chunks 2 and 3 served from GPU chunk hold
            # without ViT recompute or host H2D round-trip.
            assert encoder.call_count == 1
            assert mm_schedule.embedding_cache.host_hits == 0
            assert mm_schedule._held_chunk_embeddings == {}
            assert torch.equal(torch.cat(req1_chunks, dim=0), expected1)

            # Request 2: non-prefix reuse of img1 + new img2, with scheduler prefetch hook.
            img1_reuse = _cuda_item(1, start=10, tokens=12)
            img2_new = _cuda_item(2, start=25, tokens=8)
            fake_batch = SimpleNamespace(
                multimodal_inputs=[MultimodalInputs(mm_items=[img1_reuse, img2_new])],
                forward_mode=ForwardMode.EXTEND,
                prefix_lens=[0],
                extend_lens=[40],
                device=device,
                reqs=[SimpleNamespace(rid="req2")],
            )
            assert mm_schedule.prefetch_mm_embeddings_for_batch(fake_batch) == 1

            out2, _ = mm_schedule._get_chunked_prefill_embedding(
                encoder,
                [img1_reuse, img2_new],
                [0, 2],
                [0],
                [40],
                [list(img1_reuse.offsets) + list(img2_new.offsets)],
                torch.zeros(40, dtype=torch.long, device=device),
                owner_rids=["req2"],
            )
            assert encoder.call_count == 2
            assert encoder.call_args.args[0] == [img2_new]
            assert mm_schedule.embedding_cache.host_prefetch_hits == 1
            assert mm_schedule.embedding_cache.host_hits == 1
            assert torch.equal(out2, torch.cat([expected1, _encode_cuda([img2_new])]))

            # Token-count mismatch on host entry discards and recomputes cleanly.
            bad_img1 = _cuda_item(1, start=0, tokens=6)
            out_bad, _ = mm_schedule._get_chunked_prefill_embedding(
                encoder,
                [bad_img1],
                [0, 1],
                [0],
                [10],
                [list(bad_img1.offsets)],
                torch.zeros(10, dtype=torch.long, device=device),
                owner_rids=["req_bad"],
            )
            assert encoder.call_count == 3
            assert out_bad.shape == (6, hidden)

            # flush_cache clears host tier and forces recomputation.
            mm_schedule.clear_mm_embedding_cache()
            assert len(mm_schedule.embedding_cache) == 0
            out3, _ = mm_schedule._get_chunked_prefill_embedding(
                encoder,
                [_cuda_item(2, start=0, tokens=8)],
                [0, 1],
                [0],
                [10],
                [[(0, 7)]],
                torch.zeros(10, dtype=torch.long, device=device),
                owner_rids=["req3"],
            )
            assert encoder.call_count == 4
            assert torch.equal(out3, _encode_cuda([img2_new]))
    finally:
        mm_schedule.clear_mm_embedding_cache()
        override.restore()


@cuda
@pytest.mark.parametrize("max_size", [0, 8192])
def test_tp_ranks_keep_deterministic_host_ring_state_under_stream_skew(max_size):
    """Independent TP ranks with different CUDA stream timing must observe
    identical cache membership, ring offsets, and hit/miss decisions."""
    ranks = [MultiModalStaticCache(max_size=max_size, host_size=12288) for _ in range(4)]
    device = torch.device("cuda")

    def _state(c: MultiModalStaticCache):
        return (
            list(c.mm_cache.keys()),
            [(k, e.start, e.nbytes) for k, e in c.host_tier.index.items()],
            c.host_tier.head,
        )

    for step in range(20):
        key = f"img_{step % 6}"
        # Inject stream skew only on rank 0 to prove event timing never affects decisions.
        if step % 3 == 0:
            torch.cuda._sleep(10_000_000)
        prefetched = [r.prefetch_keys([key], device=device) for r in ranks]
        assert len(set(prefetched)) == 1

        hits = []
        for idx, r in enumerate(ranks):
            res = r.get_single(key, device=device)
            hits.append(res is not None)
            if res is None:
                emb = _emb((1024,), torch.float32, 500 + step)
                assert r.set(key, emb)
            if idx == 1 and step % 4 == 0:
                torch.cuda._sleep(10_000_000)

        assert len(set(hits)) == 1
        states = [_state(r) for r in ranks]
        assert all(s == states[0] for s in states[1:])

        if step == 10:
            for r in ranks:
                r.free("img_2")
            assert all(_state(r) == _state(ranks[0]) for r in ranks[1:])
        if step == 15:
            for r in ranks:
                r.clear()
            assert all(_state(r) == _state(ranks[0]) for r in ranks[1:])

    torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
