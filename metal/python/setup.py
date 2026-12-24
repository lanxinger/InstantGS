from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str):
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def build_extension(self, ext: Extension) -> None:
        import pybind11

        pkg_dir = Path(__file__).resolve().parent
        repo_root = pkg_dir.parent.parent
        build_dir = repo_root / "build"
        build_dir.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-S{repo_root}",
            f"-B{build_dir}",
            "-GNinja",
            "-DINSTANTGS_BUILD_PYTHON=ON",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
        ]
        subprocess.check_call(["cmake", *cmake_args])
        subprocess.check_call(["cmake", "--build", str(build_dir), "--target", "_instantgs_metal", "-j"])

        staged_dir = build_dir / "python" / "instantgs_metal"
        so_files = list(staged_dir.glob("_instantgs_metal*.so"))
        metallib = build_dir / "instantgs_metal.metallib"
        if not so_files:
            raise RuntimeError(f"Built _instantgs_metal extension not found in {staged_dir}")
        if not metallib.is_file():
            raise RuntimeError(f"instantgs_metal.metallib not found at {metallib}")

        # Copy into the package directory for editable installs and into build_lib for wheels.
        dest_dirs = [pkg_dir / "instantgs_metal"]
        if not self.inplace:
            dest_dirs.append(Path(self.build_lib) / "instantgs_metal")
        for dst in dest_dirs:
            dst.mkdir(parents=True, exist_ok=True)
            for so in so_files:
                shutil.copy2(so, dst / so.name)
            shutil.copy2(metallib, dst / metallib.name)

        # Remove stale copies in the editable destination if Python ABI changed.
        ext_fullpath = Path(self.get_ext_fullpath(ext.name))
        if not self.inplace and ext_fullpath.parent != Path(self.build_lib) / "instantgs_metal":
            ext_fullpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(so_files[0], ext_fullpath)


setup(
    ext_modules=[CMakeExtension("instantgs_metal._instantgs_metal")],
    cmdclass={"build_ext": CMakeBuild},
)
