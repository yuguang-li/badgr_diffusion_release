"""Read and validate released floor plans and load memory-mapped training arrays.

Use input_floors for home archives and trusted legacy floor inputs.
Use load_layout_cache for the RPLAN and FloorPlan60K training caches.
"""

import json
import pickle
import re
import zipfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Callable

import numpy as np

from badgr.data import legacy_floors

# Maximum vertex count, panorama count, and polygon/corner vocabulary size.
CAPACITY = {"rplan": (100, 15, 32), "zind": (300, 30, 64)}
FORMAT = "badgr-homes-v2"


def _floor_shapes(num_vertices=None, num_cameras=None, num_polygons=None, *, use_ba=True):
    """Describe the archive arrays, leaving variable dimensions open until a floor is loaded."""
    shapes = dict(
        vertices_init=(num_vertices, 2),
        camera_translations_init=(num_cameras, 2),
        camera_rotations=(num_cameras, 2),
        wall_angles_deg=(num_vertices,),
        polygon_vertex_counts=(num_polygons,),
        polygon_classes=(num_polygons,),
        polygon_adjacency=(num_polygons, num_polygons),
    )
    if use_ba:
        shapes.update(
            camera_heights=(num_cameras,),
            floor_boundary_rows=(num_cameras, 512),
            column_to_wall=(num_cameras, 512),
            valid_mask=(num_cameras, 512),
        )
    return shapes


LAYOUT_FIELDS = frozenset(_floor_shapes(use_ba=False))
FIELDS = frozenset(_floor_shapes())


@dataclass(frozen=True)
class Floor:
    """Pair a floor ID and its original noise seed offset with a lazy loader."""

    key: str
    seed_offset: int
    load: Callable[[], dict]


@contextmanager
def input_floors(source, dataset):
    """Yield floors in benchmark order and keep ZIP entries readable until exit."""
    with ExitStack() as stack:
        root = source
        if not source.is_dir():
            archive = stack.enter_context(zipfile.ZipFile(source))
            root = zipfile.Path(archive)
        if (root / "test.json").is_file():
            yield home_floors(root, dataset)
            return

        # Legacy pickles use lexicographic file order to assign noise seeds.
        paths = sorted(
            (path for path in root.iterdir() if path.is_file() and path.suffix == ".pk"),
            key=lambda path: path.name,
        )
        if len({path.name for path in paths}) != len(paths):
            raise ValueError(f"Duplicate floor names in {source}")
        yield [
            Floor(path.stem, seed_offset, partial(legacy_floors.read_pickle, path))
            for seed_offset, path in enumerate(paths)
        ]


def home_floors(root, dataset):
    """Validate the test manifest and bind each floor to its home archive."""
    manifest = json.loads((root / "test.json").read_bytes())
    version = manifest["format"]
    if (
        version not in (FORMAT, legacy_floors.FORMAT)
        or manifest["dataset"] != dataset
        or manifest["split"] != "test"
        or manifest["setting"] != "d2"
    ):
        raise ValueError("Wrong dataset or unsupported home manifest")

    floors = []
    seen_ids = set()
    for home_key, home in sorted(manifest["homes"].items()):
        if not home["floors"]:
            raise ValueError(f"Empty home: {home_key}")
        path = root / "homes" / f"{home_key}.npz"
        for floor in home["floors"]:
            floor_id = floor["id"]
            if (
                home_id(dataset, floor_id) != home_key
                or floor_id in seen_ids
                or floor["seed_offset"] != len(floors)
            ):
                raise ValueError(f"Inconsistent home or floor metadata: {floor_id}")
            seen_ids.add(floor_id)
            load = partial(read_floor, path, home, floor, dataset, version)
            floors.append(Floor(floor_id, floor["seed_offset"], load))
    return floors


def read_floor(path, home, floor, dataset, version):
    """Check the home checksum and array names, then validate the requested floor."""
    legacy = version == legacy_floors.FORMAT
    fields = legacy_floors.FIELDS if legacy else FIELDS
    content = path.read_bytes()
    if sha256(content).hexdigest() != home["sha256"]:
        raise ValueError(f"Home checksum mismatch: {path}")
    expected_keys = {f"{row['id']}/{field}" for row in home["floors"] for field in fields}
    floor_id = floor["id"]
    with np.load(BytesIO(content), allow_pickle=False) as arrays:
        if set(arrays.files) != expected_keys or len(arrays.files) != len(expected_keys):
            raise ValueError(f"Unexpected home arrays: {path}")
        floor_arrays = {field: arrays[f"{floor_id}/{field}"] for field in fields}
    if legacy:
        floor_arrays = legacy_floors.unpack(floor_arrays)
    expected_counts = legacy_floors.manifest_counts(floor) if legacy else floor
    counts = validate(floor_arrays, dataset)
    if any(expected_counts.get(key) != count for key, count in counts.items()):
        raise ValueError(f"Floor size disagrees with manifest: {floor_id}")
    return floor_arrays


def home_id(dataset, key):
    """Return the ZInD tour ID or RPLAN archive index for a valid floor ID."""
    pattern = r"[0-9]{4}_[A-Za-z0-9]+" if dataset == "zind" else r"[0-9]+"
    if not re.fullmatch(pattern, key):
        raise ValueError(f"Invalid {dataset} floor ID: {key}")
    return key.split("_")[0]


def archive_files(source, member, keys=None):
    """Yield floor IDs and raw pickle bytes from one reference directory or ZIP member folder."""
    if source.is_dir():
        for path in sorted((source / member).glob("*.pk")):
            if keys is None or path.stem in keys:
                yield path.stem, path.read_bytes()
    else:
        with zipfile.ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                path = Path(name)
                if keys is not None and path.stem not in keys:
                    continue
                if path.parent == Path(member) and path.suffix == ".pk" and not path.name.startswith("."):
                    yield path.stem, archive.read(name)


def validate(floor, dataset, *, use_ba=True):
    """Validate the floor arrays and return the three counts used in the manifest."""
    required = FIELDS if use_ba else LAYOUT_FIELDS
    invalid = (required - floor.keys()) | (floor.keys() - FIELDS)
    if invalid:
        raise ValueError(f"Unexpected or missing floor fields: {invalid}")
    max_vertices, max_cameras, index_size = CAPACITY[dataset]
    vertices = floor["vertices_init"]
    translations = floor["camera_translations_init"]
    vertex_counts = floor["polygon_vertex_counts"]
    polygon_classes = floor["polygon_classes"]
    if vertices.ndim != 2 or translations.ndim != 2 or vertex_counts.ndim != 1:
        raise ValueError("Expected vertex and camera coordinates and one vertex count per polygon")
    num_vertices, num_cameras, num_polygons = len(vertices), len(translations), len(vertex_counts)
    if not (
        0 < num_vertices <= max_vertices
        and 0 < num_cameras <= max_cameras
        and 0 < num_polygons < index_size
    ):
        raise ValueError("Floor exceeds capacity or is empty")
    counts = dict(num_vertices=num_vertices, num_cameras=num_cameras, num_polygons=num_polygons)
    for key, shape in _floor_shapes(**counts, use_ba=use_ba).items():
        if floor[key].shape != shape or not np.isfinite(floor[key]).all():
            raise ValueError(f"Invalid shape or non-finite values in {key}")
    if any(floor[field].dtype.kind != "i"
           for field in required & {"polygon_vertex_counts", "polygon_classes", "column_to_wall"}):
        raise ValueError("Polygon metadata and wall IDs must be signed integers")
    if any(floor[field].dtype.kind != "b" for field in required & {"valid_mask", "polygon_adjacency"}):
        raise ValueError("Expected boolean masks")
    if (
        vertex_counts.sum() != num_vertices
        or vertex_counts.min() < 2
        or vertex_counts.max() > index_size
        or polygon_classes.min() < 0
        or polygon_classes.max() >= 25
    ):
        raise ValueError("Inconsistent polygons")
    if not np.allclose(np.linalg.norm(floor["camera_rotations"], axis=1), 1, atol=1e-5):
        raise ValueError("Invalid camera rotation")
    if use_ba:
        wall_id = floor["column_to_wall"]
        if wall_id.min() < -1 or wall_id.max() >= num_vertices or (floor["valid_mask"] & (wall_id < 0)).any():
            raise ValueError("Invalid column-to-wall assignment")
        if (floor["camera_heights"] <= 0).any():
            raise ValueError("Invalid camera height")
    return counts


_LAYOUT_ARRAYS = ('houses_cat', 'door_masks_cat', 'self_masks_cat', 'gen_masks_cat')
_TOPOLOGY_FIELDS = ('lines', 'ilines', 'wall_groups', 'line_junctions')


class LayoutCacheBuilder:
    """Collect accepted training floors in the order used by the paired NPZ and pickle."""

    def __init__(self):
        self.arrays = {name: [] for name in _LAYOUT_ARRAYS}
        self.metadata = {key: [] for key in ('graphs', *_TOPOLOGY_FIELDS)}

    def __len__(self):
        return len(self.metadata['graphs'])

    def append(self, layout, graph, topology):
        for rows, array in zip(self.arrays.values(), layout, strict=True):
            rows.append(array)
        self.metadata['graphs'].append(graph)
        for key, value in zip(_TOPOLOGY_FIELDS, topology, strict=True):
            self.metadata[key].append(value)

    def save(self, npz_path, pk_path, **extra):
        """Stack each array once, releasing its source list before allocating the next."""
        arrays = {}
        for name, rows in self.arrays.items():
            arrays[name] = np.stack(rows)
            rows.clear()
        np.savez_compressed(npz_path, **{
            name: array.reshape(-1, array.shape[-1]) for name, array in arrays.items()
        })
        self.metadata.update(extra)
        with open(pk_path, 'wb') as handle:
            pickle.dump(self.metadata, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return tuple(arrays.values()), self.metadata


def load_layout_cache(npz_path, pk_path, dir_npy, n_max_vertex):
    """Load the same arrays and metadata returned when building a training cache."""
    with open(pk_path, 'rb') as handle:
        metadata = pickle.load(handle)
    return load_layout_arrays(npz_path, dir_npy, n_max_vertex), metadata


def load_layout_arrays(npz_path, dir_npy, n_max_vertex):
    """Restore per-floor views of the packed layout and attention masks."""
    arrays = load_mmap_from_compressed(npz_path, _LAYOUT_ARRAYS, dir_npy)
    # Some older archives wrap the flat arrays in a singleton batch.
    if arrays['houses_cat'].ndim == 3:
        arrays = {name: array[0] for name, array in arrays.items()}
    return tuple(arrays[name].reshape(-1, n_max_vertex, arrays[name].shape[-1]) for name in _LAYOUT_ARRAYS)


def load_mmap_from_compressed(npz_path, param_names, dir_npy):
    """Extract missing training arrays once and memory-map them read-only."""
    data = {}
    with zipfile.ZipFile(npz_path) as archive:
        for param in param_names:
            npy_path = Path(dir_npy) / f'{param}.npy'
            if not npy_path.is_file():
                print(f'Extracting parameter {param}')
                archive.extract(npy_path.name, dir_npy)
            print(f'Loading parameter {param}')
            data[param] = np.load(npy_path, mmap_mode='r')
    return data
