import pytest
from fem_sdk import FemError, codes, pxf
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_forms_it_cannot_do_are_refused():
    form = pxf.WeakForm({}, {"trial": ["u"], "test": ["v"], "terms": []})
    tri = pxf.ElementSpec(
        {},
        {
            "family": "Lagrange",
            "order": 1,
            "cell_type": "tri",
            "value_shape": [],
            "dofs_per_entity": {"vertex": 1, "edge": 0, "face": 0, "cell": 0},
            "continuity": "H1",
        },
    )
    rule = pxf.QuadratureRule(
        {"points": [[1 / 3, 1 / 3]], "weights": [0.5]}, {"cell_type": "tri", "degree": 1}
    )
    with pytest.raises(FemError) as e:
        FakeKernel(mod).call("compile", form=form, elements=[tri], rule=rule, targets=["cpu"])
    assert e.value.code == codes.module.not_implemented
