"""``nndesigner doctor``: which hardware can run and train models here.

GPUs are looked for two ways: through the operating system (nvidia-smi, the
Windows display adapters, lspci, system_profiler) and through PyTorch. Every
device PyTorch offers gets a small correctness check (a matrix multiply
compared with the CPU, and a backward pass) and a throughput estimate. Any gap
is explained, such as a GPU the machine has but this PyTorch build cannot use,
together with the command that fixes it.

Run it as ``nndesigner doctor`` or ``python -m nndesigner.doctor``.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .ops import human_count

SELECTOR = "https://pytorch.org/get-started/locally/"
GIB = 2**30

# CUDA builds published for each PyTorch release, as download.pytorch.org/whl/<tag>
# (read from that index in December 2026). Newer releases fall back to the selector page.
CUDA_BUILDS = {
    (2, 4): ["cu118", "cu121", "cu124"],
    (2, 5): ["cu118", "cu121", "cu124"],
    (2, 6): ["cu118", "cu124", "cu126"],
    (2, 7): ["cu118", "cu126", "cu128"],
    (2, 8): ["cu126", "cu128", "cu129"],
    (2, 9): ["cu126", "cu128", "cu129", "cu130"],
    (2, 10): ["cu126", "cu128", "cu129", "cu130"],
    (2, 11): ["cu126", "cu128", "cu129", "cu130"],
    (2, 12): ["cu126", "cu129", "cu130", "cu132"],
    (2, 13): ["cu126", "cu129", "cu130", "cu132"],
    (2, 14): ["cu126", "cu130", "cu132"],
    (2, 15): ["cu132", "cu134"],
}
PREFERRED_TAG = "cu128"  # widely published, and the first with kernels for RTX 50-series cards


@dataclass
class Gpu:
    """A graphics adapter reported by the operating system."""
    name: str
    vendor: str  # nvidia | amd | intel | apple | other
    memory_gb: float | None = None
    driver: str | None = None
    integrated: bool = False


@dataclass
class Device:
    """A device PyTorch offers, and whether it passed the check."""
    id: str  # cpu, cuda:0, xpu:0, mps
    name: str
    memory_gb: float | None = None
    free_gb: float | None = None
    notes: list[str] = field(default_factory=list)
    works: bool | None = None  # None: not tested
    error: str | None = None
    gflops: float | None = None


@dataclass
class Report:
    os: str
    system: str  # Windows | Linux | Darwin
    machine: str
    python: str
    python_exe: str
    venv: str | None
    cpu: str
    threads: int
    ram_gb: float | None
    torch: str | None
    torch_build: str
    torch_cuda: str | None
    torch_hip: str | None
    torch_path: str | None
    torch_shared: bool  # a venv using the system's PyTorch
    gpus: list[Gpu]
    driver_cuda: str | None
    devices: list[Device]
    best: str = "cpu"
    advice: list[str] = field(default_factory=list)


# ---------- what the operating system sees ----------

def _run(cmd: list[str], timeout: float = 15) -> str | None:
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        p = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


def _vendor(text: str) -> str:
    t = text.lower()
    if "nvidia" in t:
        return "nvidia"
    if "amd" in t or "advanced micro devices" in t or "radeon" in t or "ati " in t:
        return "amd"
    if "intel" in t:
        return "intel"
    if "apple" in t:
        return "apple"
    return "other"


def _is_integrated(name: str, vendor: str) -> bool:
    n = name.lower()
    if vendor == "intel":
        return "arc" not in n or "arc(tm) graphics" in n  # Core Ultra's Arc graphics are on the CPU too
    if vendor == "amd":
        return bool(re.search(r"radeon(\(tm\))?( \d{3,4}m)? graphics$|vega \d+", n))
    return vendor == "apple"


def make_gpu(name: str, vendor_hint: str = "", **kw) -> Gpu:
    vendor = _vendor(f"{name} {vendor_hint}")
    return Gpu(name.strip(), vendor, integrated=_is_integrated(name.strip(), vendor), **kw)


def parse_nvidia_smi(query_csv: str, header: str | None) -> tuple[list[Gpu], str | None]:
    """`query_csv` is `nvidia-smi --query-gpu=name,memory.total,driver_version
    --format=csv,noheader,nounits`; `header` is plain `nvidia-smi`, whose banner
    names the highest CUDA version the driver supports."""
    gpus = []
    for line in query_csv.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0]:
            mem = float(parts[1]) / 1024 if re.fullmatch(r"[\d.]+", parts[1]) else None
            gpus.append(make_gpu(parts[0], "nvidia", memory_gb=mem, driver=parts[2]))
    m = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", header or "")
    return gpus, m.group(1) if m else None


def os_gpus(system: str) -> tuple[list[Gpu], str | None]:
    nvidia: list[Gpu] = []
    driver_cuda = None
    query = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    if query:
        nvidia, driver_cuda = parse_nvidia_smi(query, _run(["nvidia-smi"]))

    others: list[Gpu] = []
    if system == "Windows":
        out = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,DriverVersion"
                    " | ConvertTo-Json -Compress"], timeout=30)
        try:
            items = json.loads(out) if out else []
        except ValueError:
            items = []
        for i in [items] if isinstance(items, dict) else items:
            if i.get("Name"):
                others.append(make_gpu(i["Name"], i.get("AdapterCompatibility") or "", driver=i.get("DriverVersion")))
    elif system == "Linux":
        for line in (_run(["lspci"]) or "").splitlines():
            if re.search(r"VGA compatible controller|3D controller|Display controller", line):
                others.append(make_gpu(line.split(": ", 1)[-1]))
    elif system == "Darwin":
        out = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=30)
        try:
            items = json.loads(out)["SPDisplaysDataType"] if out else []
        except (ValueError, KeyError):
            items = []
        for i in items:
            if i.get("sppci_model"):
                others.append(make_gpu(i["sppci_model"], i.get("spdisplays_vendor", "")))

    if nvidia:  # nvidia-smi has the better names, memory and driver numbers
        others = [g for g in others if g.vendor != "nvidia"]
    return nvidia + others, driver_cuda


def _cpu_name(system: str) -> str:
    try:
        if system == "Windows":
            import winreg
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if system == "Darwin":
            name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
            if name:
                return name.strip()
    except (OSError, ImportError):
        pass
    return platform.processor() or platform.machine()


def _ram_bytes(system: str) -> int | None:
    try:
        if system == "Windows":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "page_total", "page_avail",
                                                      "virt_total", "virt_avail", "ext_avail")]

            m = MemoryStatus()
            m.dwLength = ctypes.sizeof(MemoryStatus)
            return m.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        return None


# ---------- what PyTorch sees ----------

def torch_devices(torch, cpu_name: str) -> list[Device]:
    devices = [Device("cpu", cpu_name, notes=[f"PyTorch uses {torch.get_num_threads()} threads"])]
    try:
        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False
    for i in range(torch.cuda.device_count() if cuda else 0):
        p = torch.cuda.get_device_properties(i)
        d = Device(f"cuda:{i}", p.name, memory_gb=p.total_memory / GIB)
        d.notes.append(f"ROCm, {p.gcnArchName}" if torch.version.hip else f"compute capability {p.major}.{p.minor}")
        if not torch.version.hip and p.major >= 8:
            d.notes.append("bf16")
        try:
            d.free_gb = torch.cuda.mem_get_info(i)[0] / GIB
        except Exception:
            pass
        devices.append(d)
    xpu = getattr(torch, "xpu", None)
    try:
        if xpu is not None and xpu.is_available():
            for i in range(xpu.device_count()):
                p = xpu.get_device_properties(i)
                devices.append(Device(f"xpu:{i}", p.name, memory_gb=p.total_memory / GIB, notes=["Intel XPU"]))
    except Exception:
        pass
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        devices.append(Device("mps", "Apple GPU (Metal)", notes=["shares system memory"]))
    return devices


def smoke_test(torch, device_id: str, seconds: float = 0.3) -> tuple[bool, str | None, float | None]:
    """Check results against the CPU, run a backward pass, then estimate fp32
    matrix-multiply throughput. Returns (works, error, GFLOPS)."""
    dev = torch.device(device_id)

    def sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elif dev.type == "xpu":
            torch.xpu.synchronize(dev)
        elif dev.type == "mps":
            torch.mps.synchronize()

    try:
        g = torch.Generator().manual_seed(0)
        a, b = torch.randn(64, 64, generator=g), torch.randn(64, 64, generator=g)
        if not torch.allclose((a.to(dev) @ b.to(dev)).cpu(), a @ b, atol=1e-3, rtol=1e-3):
            return False, "a matrix multiply gave different results than the CPU", None
        layer = torch.nn.Linear(64, 8).to(dev)
        layer(a.to(dev)).square().mean().backward()
        if layer.weight.grad is None or not bool(torch.isfinite(layer.weight.grad).all()):
            return False, "the backward pass did not produce gradients", None

        n = 1024 if dev.type == "cpu" else 2048
        x = torch.randn(n, n, device=dev)
        x @ x  # warm up
        sync()
        iters, start = 0, time.perf_counter()
        while True:
            for _ in range(4):
                x @ x
            iters += 4
            sync()
            elapsed = time.perf_counter() - start
            if elapsed > seconds:
                return True, None, 2 * n**3 * iters / elapsed / 1e9
    except Exception as e:  # report any failure as data, the point of a doctor
        return False, (str(e).strip().splitlines() or [type(e).__name__])[0], None


# ---------- advice ----------

def _tag_version(tag: str) -> tuple[int, int]:
    digits = tag[2:]
    return int(digits[:-1]), int(digits[-1])


def _version(text: str | None) -> tuple[int, int] | None:
    m = re.match(r"(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def cuda_tag(torch_version: str | None, driver_cuda: str | None) -> tuple[str | None, str]:
    """The CUDA build of this PyTorch release to install, or None and why not."""
    release = _version(torch_version)
    builds = CUDA_BUILDS.get(release) if release else None
    if not builds:
        return None, "unknown-release"
    driver = _version(driver_cuda)
    usable = [t for t in builds if driver is None or _tag_version(t) <= driver]
    if not usable:
        return None, "old-driver"
    return (PREFERRED_TAG if PREFERRED_TAG in usable else max(usable, key=_tag_version)), "ok"


def _pip(r: Report) -> str:
    exe = r.python_exe
    if " " in exe:
        exe = f'& "{exe}"' if r.system == "Windows" else f'"{exe}"'
    return f"{exe} -m pip"


def advise(r: Report) -> tuple[str, list[str]]:
    """Pick the device to use and explain how to make more hardware usable."""
    working = [d for d in r.devices if d.works is not False]
    gpus_ok = [d for d in working if d.id != "cpu"]
    best = max(gpus_ok, key=lambda d: d.memory_gb or 0).id if gpus_ok else "cpu"
    advice: list[str] = []
    if not r.torch:
        return "cpu", [f"PyTorch is not installed in this environment. Install it with {_pip(r)} install torch "
                       f"(see {SELECTOR} for GPU builds)."]

    has_cuda_device = any(d.id.startswith("cuda") for d in r.devices)
    base = r.torch.split("+")[0]
    for d in r.devices:
        if d.works is False:
            if "no kernel image" in (d.error or "").lower():
                advice.append(f"{d.name} is too new for PyTorch {r.torch}, which has no kernels for it. Install a "
                              f"build for a newer CUDA (cu128 or later; see {SELECTOR}).")
            else:
                advice.append(f"{d.id} ({d.name}) failed its check: {d.error}")

    nvidia = [g for g in r.gpus if g.vendor == "nvidia"]
    if nvidia and not has_cuda_device:
        name = nvidia[0].name
        if r.torch_cuda is None:
            tag, why = cuda_tag(r.torch, r.driver_cuda)
            if tag:
                where = " into this venv (the system's PyTorch stays as it is)" if r.torch_shared else ""
                advice.append(
                    f"Your {name} is not used: PyTorch {r.torch} is a CPU-only build. Install the CUDA build of "
                    f"the same version{where}; it is a download of a few GB:\n"
                    f'    {_pip(r)} install "torch=={base}+{tag}" --index-url https://download.pytorch.org/whl/{tag}\n'
                    f"Then run nndesigner doctor again.")
            elif why == "old-driver":
                advice.append(f"Your {name} is not used: PyTorch {r.torch} is a CPU-only build, and the NVIDIA "
                              f"driver (CUDA {r.driver_cuda}) is too old for its CUDA builds. Update the driver, "
                              f"then install a CUDA build from {SELECTOR}.")
            else:
                advice.append(f"Your {name} is not used: PyTorch {r.torch} is a CPU-only build. Pick a CUDA build "
                              f"for your system at {SELECTOR}"
                              + (f" (your driver supports up to CUDA {r.driver_cuda})." if r.driver_cuda else "."))
        else:
            driver, built = _version(r.driver_cuda), _version(r.torch_cuda)
            if driver and built and driver < built:
                advice.append(f"PyTorch is built for CUDA {r.torch_cuda}, but the NVIDIA driver supports only "
                              f"CUDA {r.driver_cuda}. Update the driver for your {name}.")
            else:
                advice.append(f"PyTorch is built for CUDA {r.torch_cuda} but cannot reach your {name}. Check that "
                              f"nvidia-smi works and the GPU is enabled, then run nndesigner doctor again.")

    for g in r.gpus:
        if g.vendor == "amd" and not g.integrated and not (r.torch_hip and has_cuda_device):
            how = (f"install a ROCm build of PyTorch ({SELECTOR})" if r.system == "Linux" else
                   f"PyTorch's support for AMD GPUs here is limited; see {SELECTOR}")
            advice.append(f"Your {g.name} is not used: {how}.")
        if g.vendor == "intel" and "arc" in g.name.lower() and not any(d.id.startswith("xpu") for d in r.devices):
            advice.append(f"Your {g.name} can run PyTorch through Intel's XPU build: "
                          f"{_pip(r)} install torch --index-url https://download.pytorch.org/whl/xpu (see {SELECTOR}).")
    if r.system == "Darwin" and r.machine != "arm64" and any(g.vendor == "apple" for g in r.gpus):
        advice.append("This Python runs as x86_64 (under Rosetta), which cannot use the Apple GPU. Use an arm64 "
                      "Python to get the mps device.")

    if best == "cpu" and not advice:
        advice.append("No GPU that PyTorch can use. Small models (MLPs, small CNNs, tiny transformers) train fine "
                      "on the CPU; bigger ones will be slow.")
    return best, advice


# ---------- putting it together ----------

def _torch_build(torch) -> str:
    hip = getattr(torch.version, "hip", None)
    mps = getattr(torch.backends, "mps", None)
    if torch.version.cuda:
        return f"CUDA {torch.version.cuda} build"
    if hip:
        return f"ROCm {hip} build"
    if getattr(torch.version, "xpu", None):
        return "Intel XPU build"
    if mps is not None and mps.is_built():
        return "CPU + Apple GPU build"
    return "CPU-only build"


def diagnose(smoke: bool = True) -> Report:
    system = platform.system()
    cpu = _cpu_name(system)
    ram = _ram_bytes(system)
    gpus, driver_cuda = os_gpus(system)
    venv = sys.prefix if sys.prefix != sys.base_prefix else None
    try:
        import torch
    except ImportError:
        torch = None

    r = Report(
        os=f"{system} {platform.release()} ({platform.version()})", system=system, machine=platform.machine(),
        python=platform.python_version(), python_exe=sys.executable, venv=venv, cpu=cpu,
        threads=os.cpu_count() or 1, ram_gb=ram / GIB if ram else None,
        torch=None, torch_build="not installed", torch_cuda=None, torch_hip=None, torch_path=None,
        torch_shared=False, gpus=gpus, driver_cuda=driver_cuda, devices=[Device("cpu", cpu)],
    )
    if torch is not None:
        torch_file = Path(torch.__file__).resolve()
        r.torch, r.torch_build = torch.__version__, _torch_build(torch)
        r.torch_cuda, r.torch_hip = torch.version.cuda, getattr(torch.version, "hip", None)
        r.torch_path = str(torch_file.parent.parent)
        r.torch_shared = venv is not None and not torch_file.is_relative_to(Path(sys.prefix).resolve())
        r.devices = torch_devices(torch, cpu)
        if smoke:
            for d in r.devices:
                d.works, d.error, d.gflops = smoke_test(torch, d.id)
    r.best, r.advice = advise(r)
    return r


def training_budget(r: Report) -> int | None:
    """Rough upper bound on trainable parameters: fp32 weights, gradients and
    Adam's two moments take 16 bytes per parameter, before activations."""
    d = next((d for d in r.devices if d.id == r.best), None)
    if d is None:
        return None
    if d.id.startswith(("cuda", "xpu")):
        mem = d.free_gb or d.memory_gb
        usable = mem * 0.9 if mem else None
    else:  # the CPU and Apple GPU use system memory; leave room for everything else
        usable = r.ram_gb * 0.5 if r.ram_gb else None
    return int(usable * GIB / 16) if usable else None


def format_report(r: Report) -> str:
    out = ["NN Designer doctor", "", "System"]
    out.append(f"  OS       {r.os}, {r.machine}")
    out.append(f"  Python   {r.python}" + (f", venv {r.venv}" if r.venv else ""))
    out.append(f"  CPU      {r.cpu}, {r.threads} threads")
    if r.ram_gb:
        out.append(f"  RAM      {r.ram_gb:.1f} GB")
    out.append(f"  PyTorch  {r.torch}, {r.torch_build}" if r.torch else "  PyTorch  not installed")
    if r.torch_shared:
        out.append(f"           from {r.torch_path} (this venv uses the system's packages)")

    out += ["", "Graphics hardware"]
    if not r.gpus:
        out.append("  none found")
    width = max((len(g.name) for g in r.gpus), default=0)
    for g in r.gpus:
        bits = [f"{g.memory_gb:.1f} GB"] if g.memory_gb else []
        if g.integrated:
            bits.append("integrated")
        if g.driver:
            cuda = f", supports up to CUDA {r.driver_cuda}" if g.vendor == "nvidia" and r.driver_cuda else ""
            bits.append(f"driver {g.driver}{cuda}")
        out.append(f"  {g.name.ljust(width)}   {'   '.join(bits)}")

    out += ["", "PyTorch devices"]
    for d in r.devices:
        status = {True: "ok", False: "FAILED", None: "not tested"}[d.works]
        bits = [d.name]
        if d.memory_gb:
            bits.append(f"{d.memory_gb:.1f} GB" + (f" ({d.free_gb:.1f} free)" if d.free_gb is not None else ""))
        if d.gflops:
            bits.append(f"{d.gflops:,.0f} GFLOPS fp32")
        bits += d.notes
        out.append(f"  {d.id:<7} {status:<10} {', '.join(bits)}")
        if d.error:
            out.append(f"                     {d.error}")
    if len(r.devices) == 1:
        out.append("  (no GPU devices)")

    best = next(d for d in r.devices if d.id == r.best)
    out += ["", "Verdict", f"  Models will run on {best.id}: {best.name}"
            + (f", about {best.gflops:,.0f} GFLOPS" if best.gflops else "")]
    budget = training_budget(r)
    if budget:
        out.append(f"  Training budget: roughly {human_count(budget)} parameters at most "
                   "(fp32 with Adam, before activations)")
    if r.advice:
        out += ["", "Suggestions"]
        for i, a in enumerate(r.advice, 1):
            first = True
            for line in a.splitlines():
                if line.startswith("    "):  # a command: never wrapped, so it can be copied whole
                    out.append(f"     {line}")
                    continue
                for piece in textwrap.wrap(line, 86):
                    out.append(f"  {i}. {piece}" if first else f"     {piece}")
                    first = False
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="nndesigner doctor", description=__doc__.split("\n\n")[0])
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--quick", action="store_true", help="skip the device checks and throughput estimate")
    args = p.parse_args(argv)
    report = diagnose(smoke=not args.quick)
    print(json.dumps(asdict(report), indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
