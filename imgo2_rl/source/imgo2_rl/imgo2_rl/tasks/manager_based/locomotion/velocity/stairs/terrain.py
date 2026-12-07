"""Static mixed flat/stair grid with exact, reproducible level metadata."""

import numpy as np
import trimesh

from isaaclab.terrains import TerrainGeneratorCfg, MeshPlaneTerrainCfg, TerrainImporter
from isaaclab.utils import configclass

from .geometry import (
    DEFAULT_STEP_COUNTS, DEFAULT_STEP_HEIGHTS, cell_spec, flat_columns, pyramid_boxes, validate_layout,
)


class StairTerrainGenerator:
    """TerrainImporter-compatible generator; rows are levels, columns are fixed task types.

    Unlike the default generator, no random difficulty interpolation is performed:
    the last level is exactly 18 cm. The reset event places each role on its approach.
    """

    def __init__(self, cfg, device="cpu"):
        validate_layout(cfg)
        meshes = []
        self.terrain_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3), dtype=np.float32)
        for row in range(cfg.num_rows):
            for column in range(cfg.num_cols):
                spec = cell_spec(cfg, row, column)
                offset = np.array([row * cfg.size[0], column * cfg.size[1], 0.])
                for dimensions, center in pyramid_boxes(spec, cfg.min_platform_length):
                    mesh = trimesh.creation.box(extents=dimensions)
                    mesh.apply_translation(np.asarray(center) + offset)
                    meshes.append(mesh)
                self.terrain_origins[row, column] = np.asarray(spec.origin) + offset
        self.terrain_mesh = trimesh.util.concatenate(meshes)
        self.flat_patches = {}


class StairTerrainImporter(TerrainImporter):
    def configure_env_origins(self, terrain_origins=None):
        super().configure_env_origins(terrain_origins)
        # A one-env play/preview must exercise stairs, rather than always the
        # first (flat) column of the standard importer's deterministic mapping.
        if self.cfg.num_envs == 1 and terrain_origins is not None:
            self.terrain_types[:] = flat_columns(self.cfg.terrain_generator)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]


@configclass
class StairTerrainGeneratorCfg(TerrainGeneratorCfg):
    class_type = StairTerrainGenerator
    size = (16., 16.)
    num_rows = 10
    num_cols = 15
    curriculum = True
    use_cache = False
    # Standard config field retained for configuration serialization only. The
    # custom class above uses flat_fraction and the explicit level tables.
    sub_terrains = {"layout": MeshPlaneTerrainCfg(proportion=1.)}
    step_counts: tuple[int, ...] = DEFAULT_STEP_COUNTS
    step_heights: tuple[float, ...] = DEFAULT_STEP_HEIGHTS
    tread_depths: tuple[float, ...] = (.30, .35, .40)
    flat_fraction: float = .4
    stair_width: float = 2.4
    approach_length: float = 2.
    spawn_x: float = 1.
    min_platform_length: float = 2.
    min_landing_length: float = 2.
    top_start_columns: int = 3
    ascent_only_columns: int = 3
