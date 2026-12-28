import pytest


@pytest.mark.optional
def test_torchvision_installation():
    torchvision = pytest.importorskip("torchvision")
    from pathlib import Path

    package_path = Path(torchvision.__file__)
    assert package_path.is_file()
    print(package_path)
    print([item.name for item in package_path.parent.iterdir()])
