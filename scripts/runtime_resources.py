"""Resource checks for one CPU benchmark workload."""
import re
import shutil
import subprocess
import sys
from pathlib import Path


def available_ram_bytes() -> int:
    if sys.platform.startswith("linux"):
        values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available = int(values["MemAvailable"].split()[0]) * 1024
        for limit, usage in (("memory.max", "memory.current"),
                             ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
            root = Path("/sys/fs/cgroup")
            maximum, current = root / limit, root / usage
            if maximum.is_file() and current.is_file():
                value = maximum.read_text().strip()
                if value.isdigit():
                    available = min(available, max(0, int(value) - int(current.read_text())))
        return available
    if sys.platform == "darwin":
        output = subprocess.check_output(["vm_stat"], text=True)
        page_size = int(re.search(r"page size of (\d+)", output)[1])
        pages = sum(int(value) for value in re.findall(r"Pages (?:free|inactive|speculative):\s+(\d+)", output))
        return page_size * pages
    raise OSError("RAM detection is supported on Linux and macOS")


def required_ram_bytes(count: int, dimension: int) -> int:
    # Mapped vectors, native IVF storage, and room for work arrays and validation.
    return 2 * count * dimension * 4 + 128 * count + 768 * 1024**2


def require_memory(count: int, dimension: int) -> None:
    needed, available = required_ram_bytes(count, dimension), available_ram_bytes()
    if needed > available:
        raise OSError(f"Estimated RAM requirement {needed / 1e9:.2f} GB exceeds "
                      f"currently available RAM {available / 1e9:.2f} GB")


def require_disk(path: Path, needed: int) -> None:
    free = shutil.disk_usage(path).free
    if free < needed:
        raise OSError(f"{path} has {free / 1e9:.2f} GB free; need {needed / 1e9:.2f} GB")
