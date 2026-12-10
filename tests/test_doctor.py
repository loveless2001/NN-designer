from nndesigner.doctor import (Device, Report, advise, cuda_tag, diagnose, format_report, make_gpu,
                               parse_nvidia_smi)

QUERY = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144, 621.40\n"
OLD_BANNER = "| NVIDIA-SMI 560.94     Driver Version: 560.94     CUDA Version: 12.6     |"
NEW_BANNER = "| NVIDIA-SMI 621.40     KMD Version: 621.40     CUDA UMD Version: 13.5     |"


def test_parses_nvidia_smi_old_and_new_banners():
    gpus, cuda = parse_nvidia_smi(QUERY, OLD_BANNER)
    assert cuda == "12.6"
    assert (gpus[0].name, gpus[0].vendor, gpus[0].memory_gb, gpus[0].driver) == (
        "NVIDIA GeForce RTX 3060 Laptop GPU", "nvidia", 6.0, "621.40")
    assert parse_nvidia_smi(QUERY, NEW_BANNER)[1] == "13.5"
    assert parse_nvidia_smi("", None) == ([], None)


def test_tells_integrated_graphics_apart():
    assert make_gpu("AMD Radeon(TM) Graphics", "Advanced Micro Devices, Inc.").integrated
    assert make_gpu("AMD Radeon 780M Graphics").integrated
    assert not make_gpu("AMD Radeon RX 7900 XTX").integrated
    assert make_gpu("Intel(R) Iris(R) Xe Graphics").integrated
    assert make_gpu("Intel(R) Arc(TM) Graphics").integrated  # Core Ultra
    assert not make_gpu("Intel(R) Arc(TM) A770 Graphics").integrated


def test_picks_a_cuda_build_the_driver_can_run():
    assert cuda_tag("2.8.0+cpu", "13.5") == ("cu128", "ok")
    assert cuda_tag("2.6.0", "12.4") == ("cu124", "ok")
    assert cuda_tag("2.13.1", "13.5") == ("cu132", "ok")  # no cu128 for this release
    assert cuda_tag("2.8.0", None) == ("cu128", "ok")
    assert cuda_tag("2.8.0", "12.2") == (None, "old-driver")
    assert cuda_tag("3.0.0", "13.5") == (None, "unknown-release")


def report(gpus=(), devices=None, torch="2.8.0+cpu", torch_cuda=None, driver_cuda="13.5", shared=False,
           system="Windows", exe=r"C:\venv\Scripts\python.exe"):
    return Report(
        os=system, system=system, machine="AMD64", python="3.13", python_exe=exe, venv=None, cpu="CPU",
        threads=8, ram_gb=16.0, torch=torch, torch_build="", torch_cuda=torch_cuda, torch_hip=None,
        torch_path=None, torch_shared=shared, gpus=list(gpus), driver_cuda=driver_cuda,
        devices=devices or [Device("cpu", "CPU", works=True, gflops=300)],
    )


def test_cpu_only_build_with_an_nvidia_gpu_gets_the_install_command():
    r = report([make_gpu("NVIDIA GeForce RTX 3060", "nvidia")], shared=True)
    best, advice = advise(r)
    assert best == "cpu" and len(advice) == 1
    assert 'pip install "torch==2.8.0+cu128" --index-url https://download.pytorch.org/whl/cu128' in advice[0]
    assert "into this venv" in advice[0]
    spaced = report([make_gpu("NVIDIA GeForce RTX 3060", "nvidia")], exe=r"C:\My Envs\python.exe")
    assert r'& "C:\My Envs\python.exe" -m pip' in advise(spaced)[1][0]  # runnable in PowerShell


def test_a_working_gpu_is_chosen_and_needs_no_advice():
    devices = [Device("cpu", "CPU", works=True), Device("cuda:0", "RTX 3060", memory_gb=6.0, works=True)]
    r = report([make_gpu("NVIDIA GeForce RTX 3060", "nvidia")], devices, torch="2.8.0+cu128", torch_cuda="12.8")
    assert advise(r) == ("cuda:0", [])


def test_failing_gpu_is_not_chosen_and_kernel_errors_are_explained():
    devices = [Device("cpu", "CPU", works=True),
               Device("cuda:0", "RTX 5090", works=False, error="CUDA error: no kernel image is available")]
    r = report([make_gpu("NVIDIA GeForce RTX 5090", "nvidia")], devices, torch="2.6.0+cu124", torch_cuda="12.4")
    best, advice = advise(r)
    assert best == "cpu" and "too new" in advice[0]


def test_old_driver_and_plain_cpu_machines():
    old = report([make_gpu("NVIDIA GeForce GTX 1060", "nvidia")], driver_cuda="11.4")
    assert "too old" in advise(old)[1][0]
    plain = report([make_gpu("AMD Radeon(TM) Graphics")], driver_cuda=None)
    assert "train fine on the CPU" in advise(plain)[1][0]  # integrated graphics are not worth advice


def test_diagnoses_this_machine():
    r = diagnose()
    cpu = r.devices[0]
    assert cpu.id == "cpu" and cpu.works and cpu.gflops > 0
    assert r.best in {d.id for d in r.devices}
    text = format_report(r)
    assert "PyTorch devices" in text and "Models will run on" in text
