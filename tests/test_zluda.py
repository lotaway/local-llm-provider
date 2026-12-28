import ctypes
import os
import platform
import struct
import subprocess
import sys

import pytest


def pe_machine(path):
    with open(path, "rb") as file:
        file.seek(0x3C)
        offset = struct.unpack("<I", file.read(4))[0]
        file.seek(offset + 4)
        return struct.unpack("<H", file.read(2))[0]


def machine_name(machine):
    return {0x8664: "x64", 0x014C: "x86", 0xAA64: "arm64"}.get(machine, str(machine))


@pytest.mark.gpu
@pytest.mark.optional
@pytest.mark.skipif(sys.platform != "win32", reason="ZLUDA diagnostics require Windows")
def test_zluda_environment():
    print("python exe", sys.executable)
    print("python arch", platform.architecture()[0], "pointer bits", struct.calcsize("P") * 8)
    print("exec_prefix", sys.exec_prefix)

    candidates = [
        os.path.join(sys.exec_prefix, "DLLs", "nvcuda.dll"),
        os.path.join(os.path.dirname(sys.executable), "nvcuda.dll"),
    ]
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        directory = directory.strip()
        if directory:
            candidate = os.path.join(directory, "nvcuda.dll")
            if os.path.exists(candidate):
                candidates.append(candidate)

    found = list(dict.fromkeys(path for path in candidates if path and os.path.exists(path)))
    print("nvcuda.dll found", found or "NONE")

    for path in found:
        try:
            machine = pe_machine(path)
        except Exception:
            machine = None
        print("path", path, "size", os.path.getsize(path), "machine", machine_name(machine))
        try:
            library = ctypes.WinDLL(path)
            print("ctypes.WinDLL load OK", path)
            del library
        except OSError as error:
            code = getattr(error, "winerror", None) or ctypes.get_last_error()
            try:
                message = ctypes.FormatError(code) if code else None
            except Exception:
                message = None
            print("ctypes.WinDLL failed", repr(error))
            print("WinError", code, "message", message)

    hip = [
        os.path.join(directory, "amdhip64.dll")
        for directory in os.environ.get("PATH", "").split(os.pathsep)
        if os.path.exists(os.path.join(directory, "amdhip64.dll"))
    ]
    system_hip = os.path.join(
        os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "System32",
        "amdhip64.dll",
    )
    if os.path.exists(system_hip):
        hip.append(system_hip)
    print("amdhip64.dll found", hip or "NONE")

    runtimes = ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"]
    found_runtimes = [
        os.path.join(directory, runtime)
        for runtime in runtimes
        for directory in os.environ.get("PATH", "").split(os.pathsep)
        if os.path.exists(os.path.join(directory, runtime))
    ]
    print("msvc runtimes found", found_runtimes or "NONE")

    try:
        import torch

        print("torch.version.cuda", getattr(torch.version, "cuda", None))
        print("torch.cuda.is_available()", torch.cuda.is_available())
    except Exception as error:
        print("import torch raised", repr(error))
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                'import torch; print(getattr(torch.version,"cuda",None)); print(torch.cuda.is_available())',
            ],
            capture_output=True,
            text=True,
        )
        print("subprocess stdout")
        print(process.stdout)
        print("subprocess stderr")
        print(process.stderr)
