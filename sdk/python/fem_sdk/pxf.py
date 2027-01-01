"""PXF objects: numpy arrays plus header fields (the PXF 1.0 types).

Every type has a class of its own. Arrays and header fields are attributes, and
an array inside a group is reached by its path::

    mesh.points
    mesh["blocks/0/connectivity"]
    matrix.shape

Objects from the kernel are read-only. Objects a module builds are checked when
they are built: names, dtypes, shapes, units (D-015) and index ranges (D-076).
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, ClassVar, NamedTuple

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from . import codes
from . import units as _units
from ._pxf_types import TYPES, ArraySpec, TypeSpec
from .errors import FemError
from .shm import DTYPES, NAMES

I32_MAX = 2**31 - 1


class Meta(dict[str, Any]):
    """Header fields. A field that got a new name says so when asked by its old one."""

    def __init__(self, type_name: str, fields: Mapping[str, Any]) -> None:
        super().__init__(fields)
        self._type = type_name

    def _ask(self, key: Any) -> None:
        if key not in self and (now := _new_name(TYPES[self._type], key)):
            raise KeyError(f"the header of {self._type} has no {key!r}{now}")

    def __getitem__(self, key: str) -> Any:
        self._ask(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self._ask(key)
        return super().get(key, default)


class PxfObject:
    """One PXF object. Use the class of its type, such as :class:`Vector`."""

    TYPE: ClassVar[str] = ""

    #: path = array
    arrays: dict[str, np.ndarray]
    #: header fields of the type
    meta: dict[str, Any]
    #: path = unit; index arrays have none
    units: dict[str, str]
    #: what a service said besides the object, such as ``iterations``
    info: dict[str, Any]
    #: the kernel's name for it, valid during the current call
    ref: str | None
    #: its header as the kernel sent it
    header: Mapping[str, Any] | None

    def __init__(
        self,
        arrays: Mapping[str, Any] | None = None,
        meta: Mapping[str, Any] | None = None,
        units: str | Mapping[str, str] | None = None,
    ) -> None:
        if not self.TYPE:
            raise TypeError("use the class of the object's type, such as pxf.Vector")
        spec = TYPES[self.TYPE]
        self.__dict__["arrays"] = {}
        self.meta = Meta(self.TYPE, _json(meta or {}))
        for old, new in spec.renamed.items():
            if old in self.meta:
                raise FemError(
                    codes.pxf.schema_,
                    f"{self.TYPE}: the header field {old!r} is called {new!r} now",
                )
        self.units = {}
        self.info = {}
        self.ref = None
        self.header = None
        for path, value in (arrays or {}).items():
            if value is None:
                continue
            a = _find(spec, self.TYPE, path)
            self.arrays[path] = _convert(path, a, value)
            unit = _unit_of(path, a, units)
            if unit is not None:
                self.units[path] = unit
        check(self)

    @classmethod
    def _received(
        cls,
        arrays: dict[str, np.ndarray],
        units: dict[str, str],
        header: Mapping[str, Any],
        ref: str | None,
        info: dict[str, Any],
    ) -> PxfObject:
        """An object the kernel already checked."""
        c = BY_TYPE.get(header["type"])
        if c is None:
            raise FemError(codes.pxf.version, f"this SDK does not know the type {header['type']}")
        self = c.__new__(c)
        self.__dict__["arrays"] = arrays
        self.meta = Meta(header["type"], header.get("meta") or {})
        self.units = units
        self.info = info
        self.ref = ref
        self.header = header
        return self

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "arrays":
            raise AttributeError(name)
        for d in (self.arrays, self.meta, self.info):
            if name in d:
                return d[name]
        spec = TYPES[self.TYPE]
        if any(a.path == name and not a.required for a in spec.arrays):
            return None  # an optional array that is not there
        have = [*self.arrays, *self.meta, *self.info]
        now = _new_name(spec, name)
        raise AttributeError(
            f"{self.TYPE} has no {name!r}{now}; it has {', '.join(have) or 'nothing'}"
        )

    def __getitem__(self, path: str) -> np.ndarray:
        if path not in self.arrays and (now := _new_name(TYPES[self.TYPE], path)):
            raise KeyError(f"{self.TYPE} has no {path!r}{now}")
        return self.arrays[path]

    def __contains__(self, path: object) -> bool:
        return path in self.arrays

    def __repr__(self) -> str:
        arrays = ", ".join(
            f"{p}: {NAMES.get(a.dtype, a.dtype)}{list(a.shape)}" for p, a in self.arrays.items()
        )
        return f"<{self.TYPE} {arrays or self.meta}>"


class _ArrayLike(PxfObject, NDArrayOperatorsMixin):
    """An object that is one array, and works like it in numpy expressions."""

    MAIN: ClassVar[str] = "values"

    def __init__(
        self,
        values: Any = None,
        meta: Mapping[str, Any] | None = None,
        units: str | Mapping[str, str] | None = None,
    ) -> None:
        arrays = values if isinstance(values, Mapping) else {self.MAIN: values}
        super().__init__(arrays, meta, units)

    @property
    def _main(self) -> np.ndarray:
        return self.arrays[self.MAIN]

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        a = self._main
        if dtype is not None and np.dtype(dtype) != a.dtype:
            return a.astype(dtype)
        return a.copy() if copy else a

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if "out" in kwargs:
            kwargs["out"] = tuple(plain(x) for x in kwargs["out"])
        return getattr(ufunc, method)(*(plain(x) for x in inputs), **kwargs)

    def __getitem__(self, key: Any) -> Any:
        return self.arrays[key] if isinstance(key, str) else self._main[key]

    def __len__(self) -> int:
        return len(self._main)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._main)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._main.shape

    @property
    def size(self) -> int:
        return self._main.size

    def copy(self) -> np.ndarray:
        """The values as a numpy array of the module's own."""
        return self._main.copy()

    # __eq__ of the mixin compares element by element, as numpy does.
    __hash__ = object.__hash__


class Array(_ArrayLike):
    """A plain array: values, or indices. It works like the one it holds."""

    TYPE = "Array"

    @property
    def data(self) -> np.ndarray:
        """Whichever of the two it holds."""
        return next(iter(self.arrays.values()))

    @property
    def _main(self) -> np.ndarray:
        return self.data


class Vector(_ArrayLike):
    """A vector of dof values."""

    TYPE = "Vector"


class Solution(_ArrayLike):
    """A solution at one time."""

    TYPE = "Solution"


class Field(_ArrayLike):
    """Values at nodes, cells, dofs or quadrature points."""

    TYPE = "Field"


class ErrorIndicator(_ArrayLike):
    """An error estimate per cell, for refinement."""

    TYPE = "ErrorIndicator"


class LocalMatrices(_ArrayLike):
    """One dense matrix per cell."""

    TYPE = "LocalMatrices"


class LocalVectors(_ArrayLike):
    """One dense vector per cell."""

    TYPE = "LocalVectors"


class CsrMatrix(PxfObject):
    """A sparse matrix in compressed rows."""

    TYPE = "CsrMatrix"

    @classmethod
    def build(
        cls,
        indptr: Any,
        indices: Any,
        data: Any,
        shape: tuple[int, int],
        units: str = "1",
        *,
        symmetric: bool | None = None,
        spd_hint: bool | None = None,
    ) -> CsrMatrix:
        meta: dict[str, Any] = {"shape": [int(n) for n in shape]}
        if symmetric is not None:
            meta["symmetric"] = symmetric
        if spd_hint is not None:
            meta["spd_hint"] = spd_hint
        return cls({"indptr": indptr, "indices": indices, "data": data}, meta, units)

    @classmethod
    def from_scipy(cls, a: Any, units: str = "1") -> CsrMatrix:
        """From any scipy sparse matrix."""
        a = a.tocsr()
        if not a.has_sorted_indices:
            a = a.sorted_indices()  # a copy: the matrix of the caller stays as it is
        return cls.build(a.indptr, a.indices, a.data, a.shape, units)

    @property
    def shape(self) -> tuple[int, int]:
        n, m = self.meta["shape"]
        return (n, m)

    def to_scipy(self) -> Any:
        """As a ``scipy.sparse.csr_matrix`` over the same values (needs scipy)."""
        from scipy.sparse import csr_matrix

        return csr_matrix((self.data, self.indices, self.indptr), shape=self.shape)

    def to_dense(self) -> np.ndarray:
        """As a dense numpy array, for small matrices and tests."""
        out = np.zeros(self.shape)
        rows = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        np.add.at(out, (rows, self.indices), self.data)
        return out

    def __matmul__(self, x: Any) -> np.ndarray:
        v = np.asarray(x)
        rows = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        terms = self.data.reshape(-1, *(1,) * (v.ndim - 1)) * v[self.indices]
        out = np.zeros((self.shape[0], *v.shape[1:]))
        np.add.at(out, rows, terms)
        return out


class MeshBlock(NamedTuple):
    """One block of cells or facets of a :class:`Mesh`."""

    cell_type: str
    order: int | None
    connectivity: np.ndarray | None
    tags: np.ndarray | None


class Mesh(PxfObject):
    """A mesh in pxf-1 node ordering."""

    TYPE = "Mesh"

    @classmethod
    def build(
        cls,
        points: Any,
        units: str,
        blocks: Sequence[tuple[Any, ...]],
        cell_tags: Any = None,
        facet_tags: Sequence[tuple[Any, ...]] | None = None,
        tag_names: Mapping[int, str] | None = None,
        *,
        dim: int | None = None,
        node_ordering: str = "pxf-1",
        hanging_faces: bool | None = None,
    ) -> Mesh:
        """A mesh from plain arrays.

        points: (N, gdim) coordinates; padded to three columns (D-077).
        blocks: ``(cell type, connectivity)`` or ``(cell type, connectivity, order)``.
        cell_tags: one array per block, or one array over all cells in order.
        facet_tags: tagged facets, ``(facet type, connectivity, tags)`` or with the
            order as fourth entry.
        tag_names: ``{tag: name}``.
        dim: topological dimension; taken from the first cell type when left out.
        """
        p = np.asarray(points, dtype=np.float64)
        if p.ndim != 2 or not 1 <= p.shape[1] <= 3:
            raise FemError(codes.pxf.shape, f"points must be (N, 1..3), found {p.shape}")
        gdim = p.shape[1]
        if gdim < 3:
            p = np.hstack([p, np.zeros((len(p), 3 - gdim))])
        if not blocks:
            raise FemError(codes.pxf.schema_, "a mesh needs at least one block of cells")
        arrays: dict[str, Any] = {"points": p}
        cells, sizes = [], []
        for i, (name, conn, *order) in enumerate(blocks):
            conn = np.asarray(conn)
            arrays[f"blocks/{i}/connectivity"] = conn
            sizes.append(len(conn))
            cells.append(_block(name, order))
        if cell_tags is not None:
            for i, t in enumerate(_split(cell_tags, sizes)):
                arrays[f"blocks/{i}/cell_tags"] = t
        meta: dict[str, Any] = {
            "cell_blocks": cells,
            "dim": _dim(cells[0]["cell_type"], gdim) if dim is None else dim,
            "gdim": gdim,
            "node_ordering": node_ordering,
        }
        if facet_tags is not None:
            facets = []
            for i, (name, conn, tags, *order) in enumerate(facet_tags):
                arrays[f"facets/{i}/connectivity"] = conn
                arrays[f"facets/{i}/tags"] = tags
                facets.append(_block(name, order))
            meta["facet_blocks"] = facets
        if tag_names:
            meta["tag_names"] = {str(k): v for k, v in tag_names.items()}
        if hanging_faces is not None:
            meta["hanging_faces"] = hanging_faces
        return cls(arrays, meta, units)

    @property
    def blocks(self) -> list[MeshBlock]:
        """The blocks of cells."""
        return [
            MeshBlock(
                b["cell_type"],
                b.get("order"),
                self.arrays.get(f"blocks/{i}/connectivity"),
                self.arrays.get(f"blocks/{i}/cell_tags"),
            )
            for i, b in enumerate(self.meta["cell_blocks"])
        ]

    @property
    def facets(self) -> list[MeshBlock]:
        """The blocks of tagged facets."""
        return [
            MeshBlock(
                b["cell_type"],
                b.get("order"),
                self.arrays.get(f"facets/{i}/connectivity"),
                self.arrays.get(f"facets/{i}/tags"),
            )
            for i, b in enumerate(self.meta.get("facet_blocks") or [])
        ]


def _block(name: str, order: Sequence[int]) -> dict[str, Any]:
    return {"cell_type": name, "order": int(order[0])} if order else {"cell_type": name}


def _split(tags: Any, sizes: list[int]) -> list[Any]:
    if isinstance(tags, (list, tuple)) and tags and np.ndim(tags[0]) == 1:
        if len(tags) != len(sizes):
            raise FemError(
                codes.pxf.shape, f"cell_tags has {len(tags)} arrays for {len(sizes)} blocks"
            )
        return list(tags)
    t = np.asarray(tags)
    if len(t) != sum(sizes):
        raise FemError(codes.pxf.shape, f"cell_tags has {len(t)} entries for {sum(sizes)} cells")
    return np.split(t, np.cumsum(sizes)[:-1])


def _dim(cell_type: str, gdim: int) -> int:
    base = cell_type.rstrip("0123456789")
    dims = {"point": 0, "vertex": 0, "line": 1, "interval": 1, "tri": 2, "triangle": 2, "quad": 2}
    dims.update({"tet": 3, "hex": 3, "wedge": 3, "pyramid": 3, "polygon": 2, "polyhedron": 3})
    return dims.get(base, gdim)


# Types without more than their arrays and meta (``o.points``, ``o.meta``).


class AuxDecl(PxfObject):
    """Storage a form_transform asks for: an auxiliary field or per-quadrature-point state (D-041)."""

    TYPE = "AuxDecl"


class BasisTable(PxfObject):
    """Basis values and derivatives at reference points."""

    TYPE = "BasisTable"


class CellBatch(PxfObject):
    """A block of cells for a formulation: basis, geometry and coefficients at quadrature points
    (D-063, D-086)."""

    TYPE = "CellBatch"


class CellMap(PxfObject):
    """Parent cell of every new cell after refining or coarsening (D-097)."""

    TYPE = "CellMap"


class CompiledFormulation(PxfObject):
    """A T2 library with the kernels a form_compiler built (D-030)."""

    TYPE = "CompiledFormulation"


class Constraints(PxfObject):
    """General linear constraints u_r = sum_j a_rj u_j + g_r in CSR form (D-022)."""

    TYPE = "Constraints"


class DofMap(PxfObject):
    """Global dof numbers per cell (D-043, D-076, D-083)."""

    TYPE = "DofMap"


class EigenResult(PxfObject):
    """Eigenpairs from linalg/1 eigen (D-117, D-118). Complex only here."""

    TYPE = "EigenResult"


class ElementSpec(PxfObject):
    """A local element (element/1, D-043, D-060)."""

    TYPE = "ElementSpec"


class FacetBatch(PxfObject):
    """A block of facets: as CellBatch, with normals and, on interior facets, the '-' side (D-020)."""

    TYPE = "FacetBatch"


class MeshTopology(PxfObject):
    """Which vertices, edges, facets and cells of a mesh belong together (D-077).

    A function_space module gets the tables that it lists in its capability ``topology``.
    """

    TYPE = "MeshTopology"

    @property
    def vertex_points(self) -> np.ndarray:
        """The mesh point of every vertex."""
        return self.arrays["vertex_points"]

    def table(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Offsets and targets of a table: ``cells_edges`` has the edges of cell ``c`` in
        ``targets[offsets[c]:offsets[c + 1]]``."""
        return self.arrays[f"tables/{name}/offsets"], self.arrays[f"tables/{name}/targets"]


class FieldSplit(PxfObject):
    """The block structure of a mixed system, for block preconditioners (D-025)."""

    TYPE = "FieldSplit"


class LinalgReport(PxfObject):
    """What a linear solve did."""

    TYPE = "LinalgReport"


class Operator(PxfObject):
    """A linear operator without a matrix (D-089): modules apply it with core.linalg.matvec."""

    TYPE = "Operator"


class QuadratureRule(PxfObject):
    """Quadrature points and weights on a reference cell."""

    TYPE = "QuadratureRule"


class RefCell(PxfObject):
    """A reference cell descriptor registered by a module (D-042, D-024). Meta only."""

    TYPE = "RefCell"


class SpaceParts(PxfObject):
    """What a function_space module builds: dof map, extraction, weights, implied constraints
    (D-060, D-082, D-083)."""

    TYPE = "SpaceParts"


class TimeSystem(PxfObject):
    """The time structure of the equations: sum of atoms and densities + rhs = 0 (D-033). Matrices
    and vectors are assembled through core.assemble.*, by operator name."""

    TYPE = "TimeSystem"


class WeakForm(PxfObject):
    """A weak form as a JSON tree (D-028). Meta only; fem-form checks the tree."""

    TYPE = "WeakForm"


#: type name = class
BY_TYPE: dict[str, type[PxfObject]] = {
    c.TYPE: c
    for c in list(globals().values())
    if isinstance(c, type) and issubclass(c, PxfObject) and c.TYPE
}


def plain(x: Any) -> Any:
    """The numpy array of an object that is one array; anything else as it is."""
    return x._main if isinstance(x, _ArrayLike) else x


def coerce(type_name: str, value: Any) -> PxfObject:
    """What a module may give for an object of a type: the object, a bare array,
    a scipy matrix, or a dict of arrays and header fields (with their ``units``)."""
    if isinstance(value, PxfObject):
        return value
    cls = BY_TYPE[type_name]
    if issubclass(cls, CsrMatrix) and hasattr(value, "tocsr"):
        return cls.from_scipy(value)
    if isinstance(value, Mapping):
        spec = TYPES[type_name]
        arrays = {k: v for k, v in value.items() if _match(spec, k) is not None}
        meta = {k: v for k, v in value.items() if k not in arrays and k != "units"}
        units = value.get("units")
        if isinstance(units, str) and "units" in _own_meta(type_name):
            meta["units"] = units
        o = cls.__new__(cls)
        PxfObject.__init__(o, arrays, meta, units)
        return o
    if issubclass(cls, _ArrayLike):
        a = np.asarray(value)
        if cls is Array and a.dtype.kind in "iu":
            return cls({"indices": a})
        return cls(a, units="1")
    raise FemError(codes.host.port_type, f"expected a {type_name}, found {type(value).__name__}")


def _own_meta(type_name: str) -> Mapping[str, Any]:
    from .msg import pxf as models

    return getattr(models, f"{type_name}Meta").model_fields


# ---------------------------------------------------------------- checks


def _match(spec: TypeSpec, path: str) -> ArraySpec | None:
    for a in spec.arrays:
        if a.path == path or ("*" in a.path and fnmatch.fnmatchcase(path, a.path)):
            return a
    return None


def _new_name(spec: TypeSpec, name: str) -> str:
    """What to add to a message about the old name of an array or header field."""
    new = spec.renamed.get(name)
    return f" (it is called {new!r} now)" if new else ""


def _find(spec: TypeSpec, name: str, path: str) -> ArraySpec:
    a = _match(spec, path)
    if a is None:
        have = ", ".join(x.path for x in spec.arrays) or "none"
        raise FemError(
            codes.pxf.schema_,
            f"{name} has no array {path!r}{_new_name(spec, path)}; its arrays: {have}",
        )
    return a


def _convert(path: str, a: ArraySpec, value: Any) -> np.ndarray:
    v = np.asarray(plain(value))
    want = DTYPES[a.dtype]
    if v.dtype == want:
        return v
    if want.kind == "i":
        if v.size == 0:
            return v.astype(want)
        if v.dtype.kind not in "iu":
            raise FemError(codes.pxf.dtype, f"{path} holds indices, found {v.dtype}")
        info = np.iinfo(want)
        lo, hi = int(v.min()), int(v.max())
        if lo < info.min or hi > info.max:
            raise FemError(
                codes.pxf.index_overflow,
                f"{path} is {a.dtype}, which cannot hold {hi if hi > info.max else lo}",
                hint="one object holds at most 2^31 - 1 entries of a kind",
            )
    elif v.dtype.kind not in ("iufcb" if want.kind == "c" else "iufb"):
        raise FemError(codes.pxf.dtype, f"{path} must be {a.dtype}, found {v.dtype}")
    return v.astype(want)


def _unit_of(path: str, a: ArraySpec, units: str | Mapping[str, str] | None) -> str | None:
    given = units.get(path) if isinstance(units, Mapping) else units
    if a.unit == "index":
        return None
    if a.unit == "dimensionless":
        if isinstance(units, Mapping) and given is not None:
            _units.check("1", given, path)
        return "1"
    if given is None:
        raise FemError(codes.pxf.unit_missing, f'{path} needs a unit; write "1" when it has none')
    _units.parse(given)
    return str(given)


def check(o: PxfObject) -> None:
    """The checks the kernel makes too, so that a mistake shows where it is made."""
    from pydantic import ValidationError

    from .msg import pxf as models

    spec = TYPES[o.TYPE]
    try:
        getattr(models, f"{o.TYPE}Meta").model_validate(o.meta)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(x) for x in first["loc"])
        raise FemError(codes.pxf.schema_, f"{o.TYPE} meta {where}: {first['msg']}") from None
    for a in spec.arrays:
        if a.required and a.path not in o.arrays:
            raise FemError(codes.pxf.missing_array, f"{o.TYPE} needs the array {a.path!r}")

    seen: dict[str, tuple[int, str]] = {}
    for name, pointer in spec.symbols.items():
        v: Any = o.meta
        for part in pointer.strip("/").split("/"):
            v = v[int(part)] if isinstance(v, list) else v.get(part) if v is not None else None
        if v is not None:
            seen[name] = (int(v), f"meta {pointer}")
    found = [(p, _find(spec, o.TYPE, p), v) for p, v in o.arrays.items()]
    for path, a, v in found:
        _bind(path, a, v.shape, seen)
        if a.dtype == "i32" and any(n > I32_MAX for n in v.shape):
            raise FemError(codes.pxf.index_overflow, f"{path} has more than 2^31 - 1 entries")
    for path, a, v in found:
        if a.index_of and v.size:
            bound = seen.get(_symbol(a.index_of, path)) or seen.get(a.index_of)
            if bound is None:
                raise FemError(codes.pxf.schema_, f"{path} indexes {a.index_of}, which is unknown")
            lo, hi = int(v.min()), int(v.max())
            if lo < 0 or hi >= bound[0]:
                raise FemError(
                    codes.pxf.index_range,
                    f"{path} has the entry {lo if lo < 0 else hi}, outside 0..{bound[0]}",
                )


def _symbol(name: str, path: str) -> str:
    """`C*` is a separate size in every block."""
    if not name.endswith("*"):
        return name
    return name + next((p for p in path.split("/") if p.isdigit()), "")


def _bind(
    path: str, a: ArraySpec, shape: tuple[int, ...], seen: dict[str, tuple[int, str]]
) -> None:
    rest = a.shape[-1:] == ("...",)
    dims = a.shape[:-1] if rest else a.shape
    if len(shape) < len(dims) or (len(shape) > len(dims) and not rest):
        want = f"at least {len(dims)}" if rest else str(len(dims))
        raise FemError(codes.pxf.shape, f"{path} has {len(shape)} axes, expected {want}")
    for i, (n, d) in enumerate(zip(shape, dims)):
        if d.isdigit():
            if n != int(d):
                raise FemError(codes.pxf.shape, f"axis {i} of {path} is {n}, must be {d}")
            continue
        name, _, plus = d.partition("+")
        n -= int(plus or 0)
        key = _symbol(name, path)
        old = seen.setdefault(key, (n, path))
        if n < 0 or old[0] != n:
            raise FemError(
                codes.pxf.shape,
                f"axis {i} of {path} gives {name} = {n}, but {old[1]} gives {name} = {old[0]}",
            )


def _json(v: Any) -> Any:
    """Header fields as plain JSON values."""
    if isinstance(v, Mapping):
        return {str(k): _json(x) for k, x in v.items() if x is not None}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, (np.ndarray, np.generic)):
        return v.tolist()
    return v
