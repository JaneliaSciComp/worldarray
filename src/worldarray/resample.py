"""Reading at another voxel size, axis by axis.

The target grid's voxel 0 starts at the source **corner** (or at an ``origin`` the caller
anchors elsewhere) and target voxel ``j`` is centred at ``corner + (j + 1/2) * t``, which is
source index ``p = origin + (j + 1/2) * t / s - 1/2``.

``"nearest"`` takes the source voxel whose extent holds the target centre, nearest neighbour
as ITK defines it; a centre on a voxel boundary (every even whole factor) belongs to the
upper voxel. ``"linear"`` takes the block mean when ``t / s`` is a whole number of 2 or more
and the grids are aligned (a block cut short by the end of the data is the mean of what it
has), else linear interpolation between the two neighbours, the border voxel repeated past
the first and last centre. Integer intensity dtypes are rounded back.

A target voxel outside the data (its centre past the data, or for a block mean a block that
overlaps none of it) is filled: with the padding value, or for ``"edge"`` with the border
voxel (nearest, linear) or the last block that holds data (mean). The source voxels read come from the target centres, grown by
the kernel radius, never from the box edges, so a target voxel's value depends only on its
index and the source array: two adjoining reads agree with one read across both (spec,
Behaviour 4).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .geometry import snap_integral

Method = str  # "nearest" | "linear"


@dataclass(frozen=True)
class AxisPlan:
    """How one spatial axis is resampled for target indices ``[jb, je)``."""

    lo: int  # source read range [lo, hi)
    hi: int
    inside: np.ndarray  # per target voxel: it holds data (see the module docstring)
    kind: str  # "same" | "nearest" | "linear" | "mean"
    index: np.ndarray | None = None  # nearest: source index per target voxel (clamped)
    lower: np.ndarray | None = None  # linear: lower neighbour (clamped), weight on the upper
    weight: np.ndarray | None = None
    start: np.ndarray | None = None  # mean: block [start, stop) per target voxel (clamped)
    stop: np.ndarray | None = None


def _clip_to_inside(j: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Target indices moved onto the nearest inside target voxel (edge padding)."""
    if not inside.any() or inside.all():
        return j
    held = j[inside]
    return np.clip(j, held.min(), held.max())


def plan_axis(
    n: int,
    s: float,
    t: float,
    jb: int,
    je: int,
    method: Method,
    origin: float = 0.0,
    edge: bool = False,
) -> AxisPlan:
    """``origin``: the target grid's voxel 0 corner, in source voxels from the source corner
    (0 when the two grids share a corner). ``edge``: outside target voxels repeat the
    nearest inside one instead of taking the fill."""
    j = np.arange(jb, je, dtype=float)
    ratio = t / s
    if je <= jb:
        return AxisPlan(0, 0, np.zeros(0, dtype=bool), "same")
    whole = snap_integral(ratio)
    aligned = float(snap_integral(origin)).is_integer()
    if method == "linear" and whole == np.round(whole) and whole >= 2 and aligned:
        f, o = int(whole), int(round(float(origin)))
        raw_start, raw_stop = o + j * f, o + (j + 1) * f
        inside = (raw_start < n) & (raw_stop > 0)  # the block overlaps the data at all
        if edge:
            jj = _clip_to_inside(j, inside)
            raw_start, raw_stop = o + jj * f, o + (jj + 1) * f
        start = np.clip(raw_start.astype(int), 0, n)
        stop = np.clip(raw_stop.astype(int), 0, n)
        lo = int(start[inside].min()) if inside.any() else 0
        hi = int(stop[inside].max()) if inside.any() else 0
        return AxisPlan(lo, hi, inside, "mean", start=start, stop=stop)

    centre = snap_integral(origin + (j + 0.5) * ratio)  # in source voxels from the corner
    inside = (centre >= 0) & (centre < n)
    # for nearest and linear, "edge" is the clamped source index below: the border voxel repeated
    if method == "nearest":
        # the source voxel whose extent [i, i + 1) holds the target centre: nearest neighbour as
        # ITK defines it; a centre on a boundary belongs to the upper voxel
        idx = np.clip(np.floor(centre), 0, n - 1).astype(int)
        lo, hi = _bounds(idx[inside] if not edge else idx, n)
        return AxisPlan(lo, hi, inside, "nearest", index=idx)
    if method == "linear":
        p = snap_integral(centre - 0.5)  # source index of the target centre
        pc = np.clip(p, 0, n - 1)  # border repeated past the first and last centre
        lower = np.floor(pc).astype(int)
        weight = pc - lower
        upper_needed = np.minimum(lower + 1, n - 1)
        used = np.ones_like(inside) if edge else inside
        lo, hi = _bounds(np.concatenate([lower[used], upper_needed[used]]), n)
        return AxisPlan(lo, hi, inside, "linear", lower=lower, weight=weight)
    raise ValueError(f"unknown method {method!r}; use 'nearest' or 'linear'")


def _bounds(indices: np.ndarray, n: int) -> tuple[int, int]:
    if indices.size == 0:
        return 0, 0
    return int(indices.min()), int(indices.max()) + 1


def apply_axis(block: np.ndarray, axis: int, plan: AxisPlan) -> np.ndarray:
    """``block`` (read over ``[plan.lo, plan.hi)`` along ``axis``) resampled along it."""
    if plan.kind == "same":
        return block
    if plan.kind == "nearest":
        idx = np.clip(plan.index - plan.lo, 0, max(block.shape[axis] - 1, 0))
        return np.take(block, idx, axis=axis)
    if plan.kind == "linear":
        last = max(block.shape[axis] - 1, 0)
        lower = np.clip(plan.lower - plan.lo, 0, last)
        upper = np.clip(plan.lower + 1 - plan.lo, 0, last)
        w = plan.weight.reshape([-1 if a == axis else 1 for a in range(block.ndim)])
        lo_v = np.take(block, lower, axis=axis).astype(np.float64, copy=False)
        hi_v = np.take(block, upper, axis=axis).astype(np.float64, copy=False)
        lo_v *= 1 - w  # in place: the takes are copies, and two fewer temporaries
        hi_v *= w
        lo_v += hi_v
        return lo_v
    if plan.kind == "mean":
        # integer data is summed as integers, which is exact and narrower than float64
        width = _sum_dtype(block.dtype, int(np.max(plan.stop - plan.start, initial=1)))
        sums, count = block_sums(block, axis, plan, width or np.float64)
        return sums / count.reshape([-1 if a == axis else 1 for a in range(block.ndim)])
    raise ValueError(plan.kind)


def block_sums(
    block: np.ndarray, axis: int, plan: AxisPlan, dtype
) -> tuple[np.ndarray, np.ndarray]:
    """For a mean plan, each target voxel's block summed along ``axis`` as ``dtype``, and its
    count of voxels (1 for a block that holds none, whose sum is 0). The blocks that hold
    data tile the read, one length between a first and a last cut short by the data's end,
    so each is summed once (``_tiled_sums``) and a target voxel takes its block's sum: one
    of its own for a read inside the data, the nearest one's past it under edge padding."""
    n = block.shape[axis]
    start = np.clip(plan.start - plan.lo, 0, n)
    stop = np.clip(plan.stop - plan.lo, 0, n)
    held = stop > start
    tiles = np.unique(start[held])
    sums = _tiled_sums(block, axis, np.diff(np.append(tiles, n)), dtype)
    if not held.all() or tiles.size != start.size:
        which = np.searchsorted(tiles, start)
        sums = np.take(sums, np.minimum(which, tiles.size - 1), axis=axis)
        if not held.all():
            sums[(slice(None),) * axis + (~held,)] = 0
    return sums, np.maximum(stop - start, 1)


def _tiled_sums(block: np.ndarray, axis: int, counts: np.ndarray, dtype) -> np.ndarray:
    """Sums, as ``dtype``, of the consecutive runs of ``counts`` voxels that tile ``block``
    along ``axis``: the runs between the first and the last are one length ``f``, summed as
    ``f`` strided slices added in turn (the order ``reduceat`` adds them in, at a fifth of
    its time on a 2x mean), and a first or last run cut short by the data's end is summed
    alone."""

    def part(lo, hi, step=None):
        return block[(slice(None),) * axis + (slice(lo, hi, step),)]

    f = int(counts.max())
    lead = int(counts[0]) if counts[0] < f else 0
    full = int(np.count_nonzero(counts == f))
    end = lead + full * f
    parts = []
    if lead:
        parts.append(part(0, lead).sum(axis=axis, keepdims=True, dtype=dtype))
    if full:
        sums = part(lead, end, f).astype(dtype)
        for k in range(1, f):
            sums += part(lead + k, end, f)
        parts.append(sums)
    if end < block.shape[axis]:
        parts.append(part(end, None).sum(axis=axis, keepdims=True, dtype=dtype))
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=axis)


def _sum_dtype(dtype: np.dtype, count: int) -> np.dtype | None:
    """The narrowest integer dtype holding any sum of ``count`` values of integer ``dtype``;
    None for other data, or when 64 bits are too few."""
    if dtype.kind not in "bui":
        return None
    bits = (1 if dtype.kind == "b" else dtype.itemsize * 8) + (max(count, 1) - 1).bit_length()
    for width in (16, 32, 64):
        if bits <= width:
            return np.dtype(f"{'i' if dtype.kind == 'i' else 'u'}{width // 8}")
    return None


def _exact_sum_dtype(dtype: np.dtype, plans: Sequence[AxisPlan]) -> np.dtype | None:
    """``_sum_dtype`` for block sums over every one of the mean ``plans`` at once, when
    every block's count is a power of two, so that dividing the sums once gives exactly
    what a float64 mean taken axis by axis gives (halves, quarters and eighths are exact);
    else None, and the means are taken axis by axis."""
    total = 1
    for plan in plans:
        counts = np.maximum(plan.stop - plan.start, 1)
        if np.any(counts & (counts - 1)):
            return None
        total *= int(counts.max())
    return _sum_dtype(dtype, total) if plans else None


def target_range(n: int, s: float, t: float, origin: float = 0.0) -> tuple[int, int]:
    """``[first, last)``: the target voxels of size ``t`` that overlap ``n`` source voxels of
    size ``s``, indexed on a target grid whose voxel 0 corner sits ``origin`` source voxels
    from the source corner."""
    ratio = t / s
    first = int(np.floor(snap_integral(-origin / ratio)))
    last = int(np.ceil(snap_integral((n - origin) / ratio)))
    return first, max(last, first)


def target_shape(n: int, s: float, t: float, origin: float = 0.0) -> int:
    """How many target voxels of size ``t`` cover ``n`` source voxels of size ``s``, counting
    from a target grid whose voxel 0 corner sits ``origin`` source voxels from the source
    corner: the first and last target voxels that overlap the data, inclusive."""
    first, last = target_range(n, s, t, origin)
    return last - first


def resample(
    read_index: Callable[[Sequence[int], Sequence[int], object], np.ndarray],
    shape: Sequence[int],
    dtype: np.dtype,
    spatial: Sequence[int],
    source_voxel_size: Sequence[float],
    target_voxel_size: Sequence[float],
    begin: Sequence[int],
    end: Sequence[int],
    method: Method,
    padding,
    mask: bool,
    origins: Sequence[float] | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """The target voxels ``[begin, end)`` (target indices on the spatial axes, source indices
    elsewhere) of the source read through ``read_index(begin, end, padding)``. ``origins``:
    per spatial axis, the target grid's corner in source voxels from the source corner.
    ``dtype`` is what the output is cast to when the block read comes back as the stored
    dtype; a ``read_index`` that transforms its block decides the dtype instead."""
    ndim = len(shape)
    edge = padding == "edge"
    plans: dict[int, AxisPlan] = {}
    read_begin, read_end = list(begin), list(end)
    for k, axis in enumerate(spatial):
        origin = float(origins[k]) if origins is not None else 0.0
        plan = plan_axis(
            shape[axis],
            source_voxel_size[k],
            target_voxel_size[k],
            begin[axis],
            end[axis],
            method,
            origin,
            edge,
        )
        plans[axis] = plan
        read_begin[axis], read_end[axis] = plan.lo, plan.hi

    out_shape = tuple(int(e - b) for b, e in zip(begin, end))
    inside = np.ones(out_shape, dtype=bool)
    for axis, plan in plans.items():
        inside &= plan.inside.reshape([-1 if a == axis else 1 for a in range(ndim)])

    if not inside.any() or any(read_end[a] <= read_begin[a] for a in plans):
        fill = 0 if edge else padding
        out = np.full(out_shape, fill, dtype=dtype)
        return (out, inside) if mask else out

    # the spatial axes are read exactly; the other axes pad as any index read does
    block = read_index(read_begin, read_end, padding)
    out_dtype = block.dtype if block.dtype != dtype else dtype
    out = block
    means = [a for a in plans if plans[a].kind == "mean"]
    exact = _exact_sum_dtype(block.dtype, [plans[a] for a in means])
    if exact is not None:  # integer sums over every mean axis, divided once
        count = np.ones((1,) * ndim)
        for axis in means:
            out, n = block_sums(out, axis, plans[axis], exact)
            count = count * n.reshape([-1 if a == axis else 1 for a in range(ndim)])
        out = out / count
    for axis in sorted(plans, key=lambda a: plans[a].kind != "mean"):
        if exact is None or axis not in means:
            out = apply_axis(out, axis, plans[axis])
    if np.issubdtype(out_dtype, np.integer) or np.issubdtype(out_dtype, np.bool_):
        out = np.rint(out) if out.dtype.kind == "f" else out
        if np.issubdtype(out_dtype, np.integer):
            info = np.iinfo(out_dtype)
            out = np.clip(out, info.min, info.max)
    out = np.ascontiguousarray(out.astype(out_dtype, copy=False))
    if not edge and not inside.all():
        out = out.copy()
        out[~inside] = padding
    return (out, inside) if mask else out
