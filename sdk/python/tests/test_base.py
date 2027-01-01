"""Units, errors and helpers."""

import numpy as np
import pytest

from fem_sdk import Cancelled, FemError, NumericalError, ServiceError, codes, helpers, units
from fem_sdk.errors import service_error


def test_units():
    assert units.parse("N/m^2") == units.parse("Pa")
    units.check("Pa", "N/m^2")
    with pytest.raises(FemError) as e:
        units.check("Pa", "kPa", "young")
    assert e.value.code == codes.units.mismatch
    assert "young" in str(e.value)
    with pytest.raises(FemError) as e:
        units.parse("wibble")
    assert e.value.code == codes.units.unknown_symbol
    assert units.UnitTable({"foo": "Pa"}).parse("foo") == units.parse("Pa")


def test_quantity():
    q = helpers.quantity("200e9 Pa")
    assert q.value == 200e9 and q.in_unit("N/m^2") == 200e9
    assert helpers.quantity(3).unit == "1"
    with pytest.raises(FemError):
        q.in_unit("m")
    with pytest.raises(FemError):
        helpers.quantity("ten Pa")


def test_a_quantity_is_no_tuple():
    q = helpers.quantity("3 m")
    assert (2 * q).in_unit("m") == 6 and (q * np.float64(2)).value == 6
    assert (q / 2).value == 1.5 and (-q).value == -3 and q == helpers.Quantity(3.0, "m")
    for f in (
        lambda: q + q,
        lambda: 1 - q,
        lambda: q * q,
        lambda: 2 / q,
        lambda: q < q,  # noqa: PLR0124
        lambda: float(q),
        lambda: np.ones(2) * q,
        lambda: q * np.ones(2),
        lambda: q[0],
        lambda: tuple(q),
    ):
        with pytest.raises(TypeError, match=r"use \.in_unit\('m'\)"):
            f()
    with pytest.raises(AttributeError):
        q.value = 1.0


def test_error_objects():
    try:
        try:
            raise FemError(
                "mylab.x.inner", "deep", category="numerical", details={"n": np.int64(3)}
            )
        except FemError as inner:
            raise FemError(codes.linalg.singular, "no inverse", hint="look") from inner
    except FemError as e:
        o = e.to_object()
    assert o["category"] == "numerical" and o["hint"] == "look"
    assert o["cause"]["details"] == {"n": 3}
    with pytest.raises(ValueError, match="category"):
        FemError("mylab.x.y", "no category")


def test_service_errors_show_the_reason():
    inner = {"code": "linalg.singular", "category": "numerical", "message": "no inverse"}
    outer = {
        "code": "host.service_failed",
        "category": "numerical",
        "message": "wrapped",
        "cause": inner,
    }
    e = ServiceError(outer)
    assert e.code == codes.linalg.singular and e.message == "no inverse"
    assert e.to_object() == outer


def test_what_a_smaller_step_may_help():
    def error(code, category, **more):
        inner = {"code": code, "category": category, "message": "m", **more}
        return service_error({**inner, "code": "host.service_failed", "cause": inner})

    e = error("linalg.singular", "numerical")
    assert isinstance(e, NumericalError) and isinstance(e, ServiceError)
    assert e.code == codes.linalg.singular
    assert not isinstance(error("batch.type_mismatch", "invalid_params"), NumericalError)
    assert not isinstance(error("a.b", "numerical", recoverable=False), NumericalError)
    assert isinstance(error("runtime.cancelled", "timeout_cancelled"), Cancelled)
    assert not issubclass(Cancelled, Exception)
    assert Cancelled().to_object()["code"] == "runtime.cancelled"
    own = NumericalError("mylab.x.stiff", "too stiff")
    assert own.category == "numerical" and own.to_object()["code"] == "mylab.x.stiff"


@pytest.mark.parametrize("kind", [helpers.I, helpers.PI, helpers.PID])
def test_controllers_find_the_step_size(kind):
    """With err = (dt / best)^2 the size settles just under the best one."""
    control, dt, best = kind(order=2), 1e-3, 0.1
    for _ in range(60):
        dt = control(dt, (dt / best) ** 2).dt
    assert 0.75 * best < dt < best


def test_controller_limits():
    control = helpers.PI(order=2, dt_min=0.01, dt_max=1.0)
    assert control(0.1, 1e-9) == (True, 0.2)
    assert control(0.9, 1e-9).dt == 1.0
    bad = control(0.1, float("nan"))
    assert not bad.accepted and bad.dt == pytest.approx(0.02)
    assert not control(0.1, 1.1).accepted


def test_error_estimates():
    assert helpers.wrms([1e-3, 1e-3], [1.0, 1.0], rtol=1e-3) == pytest.approx(1)
    # Where the tolerance is 0 the entry itself counts, as in core.vector.norm.
    assert helpers.wrms([3.0, 1e-3], [0.0, 1.0], rtol=1e-3) == pytest.approx(5**0.5)
    e = helpers.embedded_error([[1.0], [3.0]], [0.5, 0.5], [1.0, 0.0], 0.1)
    assert e == pytest.approx([0.1])


def test_retry():
    seen = []

    def attempt(shift):
        seen.append(shift)
        if shift < 1:
            raise FemError(codes.linalg.breakdown, "again")
        return shift

    assert helpers.retry(attempt, [0, 0.5, 1, 2], on=codes.linalg.breakdown) == 1
    assert seen == [0, 0.5, 1]
    with pytest.raises(FemError):
        helpers.retry(attempt, [0, 1], on=codes.linalg.singular)
