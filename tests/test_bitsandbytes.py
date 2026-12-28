from importlib.metadata import PackageNotFoundError, version

import pytest


@pytest.mark.optional
def test_bitsandbytes():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    try:
        version("bitsandbytes")
    except PackageNotFoundError:
        pytest.skip("bitsandbytes is not installed")

    quantization_config = transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=True,
    )

    assert quantization_config.load_in_4bit
