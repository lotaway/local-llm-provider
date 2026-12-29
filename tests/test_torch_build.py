from types import SimpleNamespace

from scripts.check_torch_build import _accelerator


def test_accelerator_detects_rocm_before_cuda():
    torch = SimpleNamespace(version=SimpleNamespace(hip="7.2", cuda=None))
    assert _accelerator(torch) == "rocm"


def test_accelerator_detects_cuda():
    torch = SimpleNamespace(version=SimpleNamespace(hip=None, cuda="12.8"))
    assert _accelerator(torch) == "cuda"


def test_accelerator_detects_available_mps():
    torch = SimpleNamespace(
        version=SimpleNamespace(hip=None, cuda=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    assert _accelerator(torch) == "mps"


def test_accelerator_falls_back_to_cpu_when_mps_is_unavailable():
    torch = SimpleNamespace(
        version=SimpleNamespace(hip=None, cuda=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    assert _accelerator(torch) == "cpu"
