"""Pyramid stair geometry shared by simulation meshes and task state."""

import math
from dataclasses import dataclass


DEFAULT_STEP_COUNTS = (2, 4, 6, 8, 10, 12, 12, 12, 12, 12)
DEFAULT_STEP_HEIGHTS = (.04, .04, .04, .04, .04, .04, .08, .12, .15, .18)

PLATFORM_END = 10
BOTTOM_START = 11
START_ON_TOP = 12
ASCENT_ONLY = 13
PYRAMID_CENTER_X = 14


@dataclass(frozen=True)
class StairSpec:
    length: float
    width: float
    approach: float
    spawn_x: float
    count: int
    height: float
    depth: float
    is_stairs: bool
    starts_on_top: bool
    ascent_only: bool

    @property
    def origin(self):
        return (self.spawn_x if self.is_stairs else self.length / 2., self.width / 2., 0.)

    @property
    def first_edge(self):
        return self.approach - self.origin[0]

    @property
    def platform_start(self):
        return self.first_edge + (self.count - 1) * self.depth if self.is_stairs else 0.

    @property
    def top_height(self):
        return self.count * self.height if self.is_stairs else 0.


def flat_columns(cfg):
    return max(1, min(cfg.num_cols - 1, round(cfg.num_cols * cfg.flat_fraction)))


def validate_layout(cfg):
    if (len(cfg.size) != 2 or any(not math.isfinite(v) or v <= 0 for v in cfg.size)
            or not isinstance(cfg.num_rows, int) or not isinstance(cfg.num_cols, int)):
        raise ValueError("tile dimensions must be finite and grid dimensions must be integers")
    if cfg.num_rows != len(cfg.step_counts) or cfg.num_rows != len(cfg.step_heights):
        raise ValueError("num_rows must match step_counts and step_heights")
    if cfg.num_rows < 1 or cfg.num_cols < 2:
        raise ValueError("stairs grid needs at least one row and two columns")
    if not 0 < cfg.flat_fraction < 1:
        raise ValueError("stairs grid must preserve both flat and stair columns")
    stairs = cfg.num_cols - flat_columns(cfg)
    if not (cfg.top_start_columns >= 1 and 0 <= cfg.ascent_only_columns < stairs - cfg.top_start_columns):
        raise ValueError("course grid needs space for continuous and top-start routes")
    if not 0 < cfg.spawn_x < cfg.approach_length:
        raise ValueError("spawn_x must lie on the lower approach")
    if not all(math.isfinite(v) and v >= 1. for v in (cfg.min_platform_length, cfg.min_landing_length)):
        raise ValueError("the platform and lower landing must each be at least one meter long")
    if not 0 < cfg.stair_width <= cfg.size[1] or not cfg.tread_depths:
        raise ValueError("invalid stair width or tread depths")
    if any(type(n) is not int or n < 1 for n in cfg.step_counts):
        raise ValueError("step_counts must contain positive integers")
    if any(not math.isfinite(h) or h <= 0 for h in cfg.step_heights):
        raise ValueError("step_heights must be positive and finite")
    if any(not math.isfinite(d) or d <= 0 for d in cfg.tread_depths):
        raise ValueError("tread depths must be positive and finite")
    span = cfg.min_platform_length + 2 * (max(cfg.step_counts) - 1) * max(cfg.tread_depths)
    margin = (cfg.size[0] - span) / 2.
    if cfg.size[0] != cfg.size[1] or margin < max(cfg.approach_length, cfg.min_landing_length):
        raise ValueError("pyramid stairs require a square tile and sufficient rim landings")


def cell_spec(cfg, row, column):
    if not 0 <= row < cfg.num_rows or not 0 <= column < cfg.num_cols:
        raise IndexError("terrain cell outside configured grid")
    stair_column = column - flat_columns(cfg)
    depth = cfg.tread_depths[stair_column % len(cfg.tread_depths)]
    count = cfg.step_counts[row]
    is_stairs = stair_column >= 0
    outer_radius = cfg.min_platform_length / 2. + (count - 1) * depth
    approach = cfg.size[0] / 2. - outer_radius if is_stairs else cfg.approach_length
    return StairSpec(
        *cfg.size, approach, cfg.spawn_x, count, cfg.step_heights[row], depth, is_stairs,
        column >= cfg.num_cols - cfg.top_start_columns, 0 <= stair_column < cfg.ascent_only_columns,
    )


def pyramid_metadata(cfg, row, column):
    """Map centerline milestones to the same terraces as the collision mesh."""
    spec = cell_spec(cfg, row, column)
    center_x = spec.length / 2. - spec.origin[0]
    half_platform = cfg.min_platform_length / 2.
    route_half_width = cfg.stair_width / 2. - .15
    if spec.is_stairs:
        route_half_width = min(route_half_width, half_platform - .15)
    platform_start = spec.platform_start
    platform_end = platform_start + cfg.min_platform_length
    bottom_start = platform_end + (spec.count - 1) * spec.depth
    route_end = spec.length - spec.origin[0] - .3
    if spec.starts_on_top:
        platform_end = spec.first_edge
        platform_start = platform_end - cfg.min_platform_length
        bottom_start = center_x - half_platform
        route_end = center_x + half_platform - .20
    return (
        float(spec.is_stairs), spec.count, spec.height, spec.depth, spec.first_edge,
        platform_start, spec.top_height, -spec.origin[0] + .2, route_end, route_half_width,
        platform_end, bottom_start, float(spec.starts_on_top), float(spec.ascent_only), center_x,
    )


def pyramid_boxes(spec, platform_length):
    """Build concentric square terraces with a raised or recessed center."""
    center = spec.length / 2.
    half_platform = platform_length / 2.
    result = [((spec.length, spec.width, .2), (center, spec.width / 2., -.1))]
    if not spec.is_stairs:
        return result

    for level in range(spec.count):
        if not spec.starts_on_top:
            side = platform_length + 2 * (spec.count - level - 1) * spec.depth
            result.append(((side, side, spec.height), (center, center, (level + .5) * spec.height)))
        else:
            inner = half_platform + level * spec.depth
            outer = center if level == spec.count - 1 else inner + spec.depth
            thickness = outer - inner
            edge_center = (outer + inner) / 2.
            height = (level + 1) * spec.height
            for sign in (-1., 1.):
                result.append(((thickness, 2 * outer, height), (center + sign * edge_center, center, height / 2.)))
                result.append(((2 * inner, thickness, height), (center, center + sign * edge_center, height / 2.)))
    return result
