import pytest


@pytest.mark.gpu
def test_rocm():
    torch = pytest.importorskip("torch")
    if torch.version.hip is None:
        pytest.skip("The installed PyTorch build does not use ROCm")
    if not torch.cuda.is_available():
        pytest.skip("No ROCm accelerator is available")

    print(torch.version.hip)
    print(torch.cuda.get_device_name(torch.cuda.current_device()))
