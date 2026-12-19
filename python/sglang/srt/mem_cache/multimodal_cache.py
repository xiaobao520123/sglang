import abc
import math
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Dict, Hashable, Iterable, List, NamedTuple, Optional, Tuple

import torch

from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator


class MultimodalCache(abc.ABC):
    @abc.abstractmethod
    def __init__(
        self,
    ): ...

    @staticmethod
    def combine_hashes(mm_hashes: List[Hashable]) -> Optional[tuple]:
        """
        Keep the ordered identities themselves as the equality key.
        """
        if not mm_hashes:
            return None
        return tuple(mm_hashes)

    @abc.abstractmethod
    def get(
        self, mm_hashes: List[Hashable], combined_hash: Optional[tuple] = None
    ) -> Optional[torch.Tensor]:
        """
        Extract the embedding with the hash-ids of the queried items. Try combined hash first, if missed, fallback to individual hashes
        The returned tensor may not be contiguous
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def set(
        self,
        mm_hash: Hashable,
        embedding: torch.Tensor,
        mm_embedding_allocator: BaseTokenToKVPoolAllocator,
    ) -> bool:
        """
        Set the embedding to the pre-allocated locations with a hash id
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def has(self, mm_hash: Hashable) -> bool:
        raise NotImplementedError()

    @abc.abstractmethod
    def free(
        self, mm_hash: Hashable, mm_embedding_allocator: BaseTokenToKVPoolAllocator
    ) -> bool:
        raise NotImplementedError()

    @abc.abstractmethod
    def clear(self):
        raise NotImplementedError()

    @abc.abstractmethod
    def available_size(self):
        raise NotImplementedError()


def _get_tensor_size(embedding: torch.Tensor):
    return embedding.untyped_storage().nbytes()


@dataclass(kw_only=True)
class EmbeddingResult:
    embedding: torch.Tensor


def _shape_token_count(shape: Tuple[int, ...]) -> int:
    """Return the flattened leading token count matching tensor.reshape(-1, shape[-1]).shape[0]."""
    if not shape or shape[-1] == 0:
        return 0
    return math.prod(shape[:-1])


class _HostEntry(NamedTuple):
    """Metadata for one contiguous embedding copy in `_HostTier.buf`.

    Inherits from tuple so index-based readers (offset at [0], nbytes at [1]) stay valid.
    """

    start: int
    nbytes: int
    dtype: torch.dtype
    shape: torch.Size
    device: torch.device
    spill_event: torch.cuda.Event


@dataclass
class _PrefetchedHostEmbedding:
    """An async H2D embedding copy launched on `_HostTier.h2d_stream`."""

    tensor: torch.Tensor
    event: Optional[torch.cuda.Event]
    expected_tokens: int
    _consumed: bool = False

    def wait(
        self, target_stream: Optional[torch.cuda.Stream] = None
    ) -> torch.Tensor:
        """Fence ``target_stream`` (default current stream) behind the H2D copy."""
        if not self._consumed:
            if self.event is not None and self.tensor.is_cuda:
                stream = (
                    target_stream
                    if target_stream is not None
                    else torch.cuda.current_stream(self.tensor.device)
                )
                stream.wait_event(self.event)
                self.tensor.record_stream(stream)
            self._consumed = True
        return self.tensor


class _HostTier:
    """Pinned host ring buffer for multimodal embeddings with async D2H/H2D.

    One pinned buffer, allocated at boot, is filled in ring order. A spill copies
    an embedding D2H on a side stream after the caller's stream; a prefetch or load
    copies it H2D on a dedicated H2D stream after the spill event. In-flight H2D
    reads are fenced by byte range so ring wraparound or ``clear()`` never overwrites
    bytes while an async H2D copy is still reading them. Because ring placement and
    evictions depend solely on deterministic byte offsets (never on CUDA event
    completion timing), all TP ranks stay in lockstep.
    """

    _MAX_TRACKED_READS = 256

    def __init__(self, nbytes: int):
        pin = torch.cuda.is_available()
        self.buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
        self.stream: Optional[torch.cuda.Stream] = None
        self.h2d_stream: Optional[torch.cuda.Stream] = None
        self.head = 0
        # key -> _HostEntry(offset, nbytes, dtype, shape, device, spill_event)
        self.index: OrderedDict[Hashable, _HostEntry] = OrderedDict()
        # Byte-range read fences: (start, end, h2d_done_event). Kept across
        # discard() and clear() so subsequent spills fence behind active H2D reads.
        self._inflight_reads: List[Tuple[int, int, torch.cuda.Event]] = []

    def _claim(self, n: int) -> Tuple[int, List[torch.cuda.Event]]:
        """Ring offset for an n-byte copy; drops overlapped entries and returns read fences."""
        start = self.head if self.head + n <= self.buf.numel() else 0
        end = start + n
        for k, e in list(self.index.items()):
            if e[0] < end and start < e[0] + e[1]:
                del self.index[k]
        overlapping_reads: List[torch.cuda.Event] = []
        if self._inflight_reads:
            remaining: List[Tuple[int, int, torch.cuda.Event]] = []
            for r_start, r_end, ev in self._inflight_reads:
                if r_start < end and start < r_end:
                    overlapping_reads.append(ev)
                else:
                    remaining.append((r_start, r_end, ev))
            self._inflight_reads = remaining
        self.head = -(-end // 512) * 512
        return start, overlapping_reads

    def _copyable(self, entry: EmbeddingResult, n: int) -> bool:
        """Copy only a plain EmbeddingResult whose contiguous CUDA tensor fits."""
        if type(entry) is not EmbeddingResult or not entry.embedding.is_cuda:
            return False
        return entry.embedding.is_contiguous() and 0 < n <= self.buf.numel()

    def _record_inflight_read(
        self, start: int, end: int, event: torch.cuda.Event
    ) -> None:
        if len(self._inflight_reads) >= self._MAX_TRACKED_READS:
            # Trim already-completed read events only; never affects index or head.
            self._inflight_reads = [
                item for item in self._inflight_reads if not item[2].query()
            ]
        self._inflight_reads.append((start, end, event))

    def spill(self, key: Hashable, entry: EmbeddingResult) -> bool:
        t = entry.embedding
        n = t.numel() * t.element_size()
        if not self._copyable(entry, n):
            return False
        if self.stream is None:
            self.stream = torch.cuda.Stream(t.device)
        start, overlapping_reads = self._claim(n)
        for read_event in overlapping_reads:
            self.stream.wait_event(read_event)
        self.stream.wait_stream(torch.cuda.current_stream(t.device))
        with torch.cuda.stream(self.stream):
            dst = self.buf[start : start + n].view(t.dtype).view(t.shape)
            dst.copy_(t, non_blocking=True)
        event = self.stream.record_event()
        t.record_stream(self.stream)
        self.index.pop(key, None)
        self.index[key] = _HostEntry(start, n, t.dtype, t.shape, t.device, event)
        return True

    def prefetch(
        self, key: Hashable, device: Optional[torch.device] = None
    ) -> Optional[_PrefetchedHostEmbedding]:
        entry = self.index.get(key)
        if entry is None:
            return None
        target_device = entry.device if device is None else device
        if target_device.type == "cuda" and target_device.index is None:
            target_device = entry.device
        expected_tokens = _shape_token_count(entry.shape)
        if target_device.type != "cuda":
            entry.spill_event.synchronize()
            src = (
                self.buf[entry.start : entry.start + entry.nbytes]
                .view(entry.dtype)
                .view(entry.shape)
            )
            return _PrefetchedHostEmbedding(
                tensor=src.to(target_device).clone(),
                event=None,
                expected_tokens=expected_tokens,
                _consumed=True,
            )
        if self.h2d_stream is None or self.h2d_stream.device != target_device:
            self.h2d_stream = torch.cuda.Stream(target_device)
        self.h2d_stream.wait_event(entry.spill_event)
        with torch.cuda.stream(self.h2d_stream):
            src = (
                self.buf[entry.start : entry.start + entry.nbytes]
                .view(entry.dtype)
                .view(entry.shape)
            )
            gpu_dst = torch.empty(entry.shape, dtype=entry.dtype, device=target_device)
            gpu_dst.copy_(src, non_blocking=True)
        load_event = self.h2d_stream.record_event()
        self._record_inflight_read(entry.start, entry.start + entry.nbytes, load_event)
        return _PrefetchedHostEmbedding(
            tensor=gpu_dst,
            event=load_event,
            expected_tokens=expected_tokens,
        )

    def load(
        self, key: Hashable, device: Optional[torch.device] = None
    ) -> Optional[EmbeddingResult]:
        handle = self.prefetch(key, device=device)
        if handle is None:
            return None
        return EmbeddingResult(embedding=handle.wait())

    def token_count(self, key: Hashable) -> Optional[int]:
        entry = self.index.get(key)
        if entry is None:
            return None
        return _shape_token_count(entry.shape)

    def discard(self, key: Hashable) -> bool:
        return self.index.pop(key, None) is not None

    def clear(self) -> None:
        self.index.clear()
        self.head = 0

    def used_bytes(self) -> int:
        return sum(e.nbytes for e in self.index.values())


class MultiModalStaticCache(MultimodalCache):
    """
    A server-level cache for multimodal embedding.
    Supports GPU-only LRU (`host_size=0`), pure pinned-host write-through
    (`max_size=0, host_size>0`), and two-tier GPU L1 + Host L2 (`max_size>0, host_size>0`).
    """

    def __init__(
        self,
        max_size: int,
        host_size: int = 0,
    ):
        super().__init__()
        self.max_size = max_size
        self.host_size = host_size
        self.mm_cache: OrderedDict[Hashable, EmbeddingResult] = OrderedDict()
        self.current_size = 0
        # Decoupled from max_size so pure host write-through (max_size=0, host_size>0)
        # works without reserving GPU HBM.
        self.host_tier = _HostTier(host_size) if host_size > 0 else None
        self._prefetched: Dict[Hashable, _PrefetchedHostEmbedding] = {}
        self.device_hits = 0
        self.host_hits = 0
        self.host_prefetch_hits = 0
        self.host_spills = 0
        self.misses = 0

    def has_device(self, mm_hash: Hashable) -> bool:
        return mm_hash in self.mm_cache

    def has_host(self, mm_hash: Hashable) -> bool:
        return self.host_tier is not None and mm_hash in self.host_tier.index

    def has_host_entries(self) -> bool:
        return self.host_tier is not None and bool(self.host_tier.index)

    def has_entries(self) -> bool:
        return bool(self.mm_cache) or self.has_host_entries()

    def get_device_single(self, mm_hash: Hashable) -> Optional[EmbeddingResult]:
        """Device-only single-item lookup (does not touch host tier)."""
        embedding = self.mm_cache.get(mm_hash)
        if embedding is not None:
            self.mm_cache.move_to_end(mm_hash)
        return embedding

    def prefetch_keys(
        self, keys: Iterable[Hashable], device: Optional[torch.device] = None
    ) -> int:
        """Start async H2D prefetch for host-cached keys of the upcoming batch."""
        self._prefetched.clear()
        if self.host_tier is None or not self.host_tier.index:
            return 0
        count = 0
        for key in keys:
            if key in self.mm_cache or key in self._prefetched:
                continue
            handle = self.host_tier.prefetch(key, device=device)
            if handle is not None:
                self._prefetched[key] = handle
                count += 1
        return count

    def clear_prefetched(self) -> None:
        self._prefetched.clear()

    def acquire_host_async(
        self, mm_hash: Hashable, device: Optional[torch.device] = None
    ) -> Optional[_PrefetchedHostEmbedding]:
        """Return an in-flight H2D handle (prefetched or newly launched) for a host hit."""
        handle = self._prefetched.pop(mm_hash, None)
        if handle is not None:
            self.host_prefetch_hits += 1
            self.host_hits += 1
            return handle
        if self.host_tier is not None:
            handle = self.host_tier.prefetch(mm_hash, device=device)
            if handle is not None:
                self.host_hits += 1
                return handle
        return None

    def get(
        self,
        mm_hashes: List[Hashable],
        combined_hash: Optional[tuple] = None,
        device: Optional[torch.device] = None,
    ) -> Optional[EmbeddingResult]:
        if combined_hash is None:
            combined_hash = self.combine_hashes(mm_hashes)
        # MultiModalStaticCache does not fallback to individual item lookup
        return self.get_single(combined_hash, device=device)

    def set(
        self,
        mm_hash: Hashable,
        embedding: EmbeddingResult,
        loc: Optional[torch.Tensor] = None,
    ) -> bool:
        assert isinstance(embedding, EmbeddingResult), embedding
        if mm_hash in self.mm_cache:
            self.mm_cache.move_to_end(mm_hash)
            return True
        tensor = embedding.embedding
        storage_size = _get_tensor_size(tensor)
        data_size = min(storage_size, tensor.element_size() * tensor.numel())
        # Pure host mode (max_size == 0) or an item larger than GPU L1:
        # write-through directly to host tier without evicting useful GPU entries.
        if self.max_size <= 0 or data_size > self.max_size:
            if self.host_tier is not None and self.host_tier.spill(mm_hash, embedding):
                self.host_spills += 1
                return True
            return False
        while self.current_size + data_size > self.max_size:
            if not self.mm_cache:
                return False
            lru_hash, lru_embedding = self.mm_cache.popitem(last=False)
            self.current_size -= _get_tensor_size(lru_embedding.embedding)
            if self.host_tier is not None and self.host_tier.spill(
                lru_hash, lru_embedding
            ):
                self.host_spills += 1

        if storage_size > data_size:
            # Clone admitted slices so one cached item cannot retain a whole batch.
            embedding = replace(embedding, embedding=tensor.clone())
        data_size = _get_tensor_size(embedding.embedding)
        self.mm_cache[mm_hash] = embedding
        self.current_size += data_size
        if self.host_tier is not None:
            self.host_tier.discard(mm_hash)
        self._prefetched.pop(mm_hash, None)
        return True

    def get_single(
        self, mm_hash: Hashable, device: Optional[torch.device] = None
    ) -> Optional[EmbeddingResult]:
        """Get a single cached embedding by its hash (no combine_hashes)."""
        embedding = self.get_device_single(mm_hash)
        if embedding is not None:
            self.device_hits += 1
            return embedding
        handle = self.acquire_host_async(mm_hash, device=device)
        if handle is not None:
            return EmbeddingResult(embedding=handle.wait())
        return None

    def has(self, mm_hash: Hashable) -> bool:
        return self.has_device(mm_hash) or self.has_host(mm_hash)

    def free(
        self,
        mm_hash: Hashable,
        mm_embedding_allocator: Optional[BaseTokenToKVPoolAllocator] = None,
    ) -> bool:
        removed = False
        if mm_hash in self.mm_cache:
            old_embedding = self.mm_cache.pop(mm_hash)
            self.current_size -= _get_tensor_size(old_embedding.embedding)
            removed = True
        if self.host_tier is not None and self.host_tier.discard(mm_hash):
            removed = True
        if self._prefetched.pop(mm_hash, None) is not None:
            removed = True
        return removed

    def clear(self):
        self.mm_cache.clear()
        self.current_size = 0
        self._prefetched.clear()
        if self.host_tier is not None:
            self.host_tier.clear()

    def stats(self) -> Dict[str, int]:
        return {
            "device_entries": len(self.mm_cache),
            "device_bytes": self.current_size,
            "device_max_bytes": self.max_size,
            "host_entries": (
                len(self.host_tier.index) if self.host_tier is not None else 0
            ),
            "host_bytes": (
                self.host_tier.used_bytes() if self.host_tier is not None else 0
            ),
            "host_max_bytes": self.host_size,
            "prefetched_entries": len(self._prefetched),
            "device_hits": self.device_hits,
            "host_hits": self.host_hits,
            "host_prefetch_hits": self.host_prefetch_hits,
            "host_spills": self.host_spills,
            "misses": self.misses,
        }

    def __len__(self):
        host_len = len(self.host_tier.index) if self.host_tier is not None else 0
        return len(self.mm_cache) + host_len

    def available_size(self):
        return self.__len__()
