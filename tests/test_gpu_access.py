from scripts.audit.check_gpu_access import classify_gpu_access, guidance_message


def test_gpu_access_classifies_cuda_ready():
    diagnosis = classify_gpu_access(
        {"import_ok": True, "cuda_build": "12.8", "cuda_available": True},
        {"available": True},
        {"/dev/nvidia0": True, "/dev/nvidiactl": True, "/dev/nvidia-uvm": True},
    )

    assert diagnosis == "cuda_ready"
    assert "CUDA is visible" in guidance_message(diagnosis)


def test_gpu_access_classifies_cpu_only_torch():
    diagnosis = classify_gpu_access(
        {"import_ok": True, "cuda_build": None, "cuda_available": False},
        {"available": True},
        {"/dev/nvidia0": True, "/dev/nvidiactl": True, "/dev/nvidia-uvm": True},
    )

    assert diagnosis == "cpu_only_torch"


def test_gpu_access_classifies_hidden_device_nodes():
    diagnosis = classify_gpu_access(
        {"import_ok": True, "cuda_build": "12.8", "cuda_available": False},
        {"available": True},
        {"/dev/nvidia0": False, "/dev/nvidiactl": False, "/dev/nvidia-uvm": False},
    )

    assert diagnosis == "sandbox_device_nodes_hidden"
    assert "GPU-visible execution" in guidance_message(diagnosis)


def test_gpu_access_classifies_driver_or_nodes_unavailable():
    diagnosis = classify_gpu_access(
        {"import_ok": True, "cuda_build": "12.8", "cuda_available": False},
        {"available": False},
        {"/dev/nvidia0": False, "/dev/nvidiactl": False, "/dev/nvidia-uvm": False},
    )

    assert diagnosis == "driver_or_device_nodes_unavailable"


def test_gpu_access_classifies_torch_import_failure():
    diagnosis = classify_gpu_access(
        {"import_ok": False, "error": "boom"},
        {"available": False},
        {"/dev/nvidia0": False, "/dev/nvidiactl": False, "/dev/nvidia-uvm": False},
    )

    assert diagnosis == "torch_import_failed"
