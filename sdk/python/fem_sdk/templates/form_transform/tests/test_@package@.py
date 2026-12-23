from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_the_form_survives():
    form = pxf.WeakForm({}, {"trial": ["u"], "test": ["v"], "terms": []})
    new = FakeKernel(mod).call("transform", form=form).form
    assert new.meta["trial"] == ["u"] and new.meta["test"] == ["v"]
