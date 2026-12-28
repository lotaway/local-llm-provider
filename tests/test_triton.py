import pytest


@pytest.mark.gpu
@pytest.mark.optional
def test_triton_environment():
    torch = pytest.importorskip("torch")
    triton = pytest.importorskip("triton")
    tl = pytest.importorskip("triton.language")

    if not torch.cuda.is_available():
        pytest.skip("Triton accelerator backend is unavailable")

    import types

    if not hasattr(triton.runtime, "backend"):
        triton.runtime.backend = types.SimpleNamespace(CUDA=None, HIP=True)

    assert triton.__version__
    assert tl is not None
