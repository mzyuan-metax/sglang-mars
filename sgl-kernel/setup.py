import os
import setuptools
import platform
import re

def get_torch_version():
    """Get the current torch version."""
    try:
        import torch
        torch_version = torch.__version__
        version = re.sub(r'\+.*$', '', torch_version)
        version ="torch" + version
        return version
    except ImportError:
        return "unknown"

def get_platform_info():
    """Get platform information for wheel naming."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    
    # Normalize platform names
    if system == "linux":
        system = "linux"
    elif system == "darwin": 
        system = "macos"
    elif system == "windows":
        system = "win"
    
    # Normalize architecture names
    if machine in ["x86_64", "amd64"]:
        arch = "x86_64"
    elif machine in ["aarch64", "arm64"]:
        arch = "aarch64"
    elif machine.startswith("arm"):
        arch = "arm"
    else:
        arch = machine
    
    return f"{system}_{arch}"


def get_hpcc_version() -> str:
    """
    Extract the HPCC/Mars stack version (env override or torch build suffix).
    """
    v = os.environ.get('HPCC_VERSION')
    if v:
        return v
    # Derive from the installed torch build suffix (e.g. 2.13.0+mars3.10.2.6)
    try:
        import torch
        tv = torch.__version__
        return tv.split('+', 1)[1] if '+' in tv else '0.0.0.0'
    except Exception:
        return '0.0.0.0'

# This is to make sure that the package supports editable installs
version = "0.4.4"
hpcc_version = get_hpcc_version()
version += "+" + hpcc_version
version += "."+get_torch_version()
setuptools.setup(version=version
)