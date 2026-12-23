import numpy as np
import pytest

from fem_sdk import FemError, codes, pxf


def fails(code, fn, *args, **kwargs):
    with pytest.raises(FemError) as e:
        fn(*args, **kwargs)
    assert e.value.code == code
    return e.value


def test_csr_matrix():
    a = pxf.CsrMatrix.build([0, 2, 3], [0, 1, 1], [4.0, 1.0, 3.0], (2, 2), "Pa")
    assert a.indptr.dtype == np.int64 and a.indices.dtype == np.int32
    assert a.to_dense().tolist() == [[4, 1], [0, 3]]
    assert (a @ np.array([1.0, 2.0])).tolist() == [6, 6]
    s = a.to_scipy()
    assert np.shares_memory(s.data, a.data)
    assert pxf.CsrMatrix.from_scipy(s).to_dense().tolist() == a.to_dense().tolist()


def test_mesh():
    m = pxf.Mesh.build(
        [[0, 0], [1, 0], [1, 1], [0, 1]],
        "m",
        [("triangle", [[0, 1, 2], [0, 2, 3]])],
        cell_tags=[7, 8],
        facet_tags=[("interval", [[0, 1]], [3])],
        tag_names={7: "steel", 3: "bottom"},
    )
    assert m.points.shape == (4, 3)
    assert m.meta["dim"] == m.meta["gdim"] == 2
    assert m.blocks[0].connectivity.dtype == np.int32
    assert m.blocks[0].tags.tolist() == [7, 8]
    assert m.facets[0].tags.tolist() == [3]


def test_wrong_objects_are_refused():
    e = fails(codes.pxf.shape, pxf.CsrMatrix.build, [0, 1], [0], [1.0, 2.0], (1, 1))
    assert "data" in str(e) or "indices" in str(e)
    fails(codes.pxf.shape, pxf.Mesh.build, np.zeros((2, 4)), "m", [])
    big = np.array([2**31])
    fails(codes.pxf.index_overflow, pxf.CsrMatrix.build, [0, 1], big, [1.0], (1, 1))


def test_vectors_behave_like_arrays():
    v = pxf.Vector(np.array([1.0, 2.0, 3.0]), units="K")
    assert (2 * v + 1).tolist() == [3, 5, 7]
    assert np.linalg.norm(v) == pytest.approx(14**0.5)
    assert v[1:].tolist() == [2, 3]
    assert len(v) == 3 and v.shape == (3,)
