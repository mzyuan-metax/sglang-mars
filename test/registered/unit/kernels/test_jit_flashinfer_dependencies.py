from pathlib import Path

import pytest

from sglang.kernels.jit.utils import deps
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_flashinfer_tree(tmp_path, monkeypatch, *, hpcc, spdlog, cutlass=True):
    root = tmp_path / "flashinfer"
    paths = ["include", "csrc"]
    if cutlass:
        paths.extend(["cutlass/include", "cutlass/tools/util/include"])
    if spdlog:
        paths.append("spdlog/include")
    for path in paths:
        (root / "data" / path).mkdir(parents=True)
    monkeypatch.setattr(deps, "_find_package_root", lambda package: root)
    monkeypatch.setattr(deps, "is_hpcc_runtime", lambda: hpcc)
    return root


def test_hpcc_flashinfer_without_spdlog(tmp_path, monkeypatch):
    make_flashinfer_tree(tmp_path, monkeypatch, hpcc=True, spdlog=False)
    paths = deps.get_flashinfer_include_paths()
    assert len(paths) == 4
    assert all(Path(path).is_dir() for path in paths)


@pytest.mark.parametrize("hpcc", [False, True])
def test_flashinfer_with_spdlog(tmp_path, monkeypatch, hpcc):
    root = make_flashinfer_tree(tmp_path, monkeypatch, hpcc=hpcc, spdlog=True)
    assert str(root / "data/spdlog/include") in deps.get_flashinfer_include_paths()


def test_non_hpcc_still_requires_spdlog(tmp_path, monkeypatch):
    make_flashinfer_tree(tmp_path, monkeypatch, hpcc=False, spdlog=False)
    with pytest.raises(RuntimeError, match="spdlog"):
        deps.get_flashinfer_include_paths()


@pytest.mark.parametrize("hpcc", [False, True])
def test_flashinfer_without_cutlass(tmp_path, monkeypatch, hpcc):
    root = make_flashinfer_tree(
        tmp_path, monkeypatch, hpcc=hpcc, spdlog=False, cutlass=False
    )
    if hpcc:
        assert deps.get_flashinfer_include_paths() == [
            str(root / "data/include"),
            str(root / "data/csrc"),
        ]
    else:
        with pytest.raises(RuntimeError, match="cutlass"):
            deps.get_flashinfer_include_paths()


@pytest.mark.parametrize("header_dir", ["include", "csrc"])
def test_hpcc_still_requires_core_headers(tmp_path, monkeypatch, header_dir):
    root = make_flashinfer_tree(tmp_path, monkeypatch, hpcc=True, spdlog=False)
    (root / "data" / header_dir).rmdir()
    with pytest.raises(RuntimeError, match="Required header path"):
        deps.get_flashinfer_include_paths()
