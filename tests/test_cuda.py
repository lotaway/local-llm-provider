import ctypes.util

import pytest


@pytest.mark.gpu
def test_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA-compatible PyTorch accelerator is available")

    print(torch.__file__)
    print(torch.version.cuda)
    print(ctypes.util.find_library("nvcuda"))
    print(torch.cuda.get_device_name(0))
