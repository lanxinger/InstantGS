from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.sdist import sdist

_NATIVE_FILES = (
    "CMakeLists.txt",
    "metal/cli/colmap_loader.h",
    "metal/cli/colmap_loader.mm",
    "metal/cli/color_match.h",
    "metal/cli/heic_capture.h",
    "metal/cli/heic_capture.mm",
    "metal/cli/plinth_align.h",
    "metal/cli/plinth_align.mm",
    "metal/cli/sfm_refine.h",
    "metal/cli/sfm_refine.mm",
    "metal/python/bindings.cpp",
    "metal/python/instantgs_metal/__init__.py",
)

_NATIVE_DIRS = (
    "metal/shaders",
    "metal/runtime",
    "metal/rasterizer",
    "metal/training",
    "metal/common",
)

_IGNORE_PATTERNS = shutil.ignore_patterns(
    "__pycache__", "*.so", "*.metallib", "*.air", "*.o", ".DS_Store"
)


class CMakeSDist(sdist):
    def make_release_tree(self, base_dir: str, files: list[str]) -> None:
        super().make_release_tree(base_dir, files)
        base_path = Path(base_dir)

        # Strip compiled editable-install artifacts so sdist stays pure source.
        pkg_sub = base_path / "instantgs_metal"
        if pkg_sub.is_dir():
            for pat in ("*.so", "*.metallib"):
                for artifact in pkg_sub.glob(pat):
                    artifact.unlink()

        pkg_dir = Path(__file__).resolve().parent
        bundled_src = pkg_dir / "_native_src"
        dest_root = base_path / "_native_src"
        if (bundled_src / "CMakeLists.txt").is_file():
            shutil.copytree(bundled_src, dest_root, ignore=_IGNORE_PATTERNS, dirs_exist_ok=True)
            return

        repo_root = pkg_dir.parent.parent
        if not (repo_root / "CMakeLists.txt").is_file():
            raise RuntimeError("Cannot locate native CMake source tree for sdist")

        dest_root.mkdir(parents=True, exist_ok=True)
        for rel in _NATIVE_FILES:
            src_file = repo_root / rel
            if not src_file.is_file():
                raise RuntimeError(f"Required native file missing for sdist: {src_file}")
            dst_file = dest_root / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
        for rel in _NATIVE_DIRS:
            src_dir = repo_root / rel
            if not src_dir.is_dir():
                raise RuntimeError(f"Required native directory missing for sdist: {src_dir}")
            shutil.copytree(src_dir, dest_root / rel, ignore=_IGNORE_PATTERNS, dirs_exist_ok=True)


class CMakeExtension(Extension):
    def __init__(self, name: str):
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def build_extension(self, ext: Extension) -> None:
        import pybind11

        pkg_dir = Path(__file__).resolve().parent
        if (pkg_dir / "_native_src" / "CMakeLists.txt").is_file():
            source_root = pkg_dir / "_native_src"
        elif (pkg_dir.parent.parent / "CMakeLists.txt").is_file():
            source_root = pkg_dir.parent.parent
        else:
            raise RuntimeError(
                f"Cannot locate CMakeLists.txt under {pkg_dir / '_native_src'} or {pkg_dir.parent.parent}"
            )

        build_dir = Path(self.build_temp).resolve() / "cmake_build"
        build_dir.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-S{source_root}",
            f"-B{build_dir}",
            "-DINSTANTGS_BUILD_PYTHON=ON",
            "-DINSTANTGS_BUILD_VIEWER=OFF",
            "-DINSTANTGS_BUILD_CLI=OFF",
            "-DINSTANTGS_BUILD_TESTS=OFF",
            "-DINSTANTGS_BUILD_STUDIO=OFF",
            "-DINSTANTGS_USE_COLMAP_SPARSE=OFF",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
        ]
        if shutil.which("ninja"):
            cmake_args.append("-GNinja")
        subprocess.check_call(["cmake", *cmake_args])
        subprocess.check_call(["cmake", "--build", str(build_dir), "--target", "_instantgs_metal", "-j"])

        staged_dir = build_dir / "python" / "instantgs_metal"
        so_files = list(staged_dir.glob("_instantgs_metal*.so"))
        metallib = build_dir / "instantgs_metal.metallib"
        if not so_files:
            raise RuntimeError(f"Built _instantgs_metal extension not found in {staged_dir}")
        if not metallib.is_file():
            raise RuntimeError(f"instantgs_metal.metallib not found at {metallib}")

        # Always stage into build_lib; setuptools temporarily sets self.inplace=False inside
        # build_ext.run() and calls copy_extensions_to_source() afterward for editable installs.
        build_pkg = Path(self.build_lib) / "instantgs_metal"
        build_pkg.mkdir(parents=True, exist_ok=True)
        for so in so_files:
            shutil.copy2(so, build_pkg / so.name)
        shutil.copy2(metallib, build_pkg / metallib.name)

        # Ensure setuptools' expected ext_fullpath also holds the module when non-inplace.
        ext_fullpath = Path(self.get_ext_fullpath(ext.name))
        if ext_fullpath.parent != build_pkg:
            ext_fullpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(so_files[0], ext_fullpath)

    def copy_extensions_to_source(self) -> None:
        super().copy_extensions_to_source()
        src_metallib = Path(self.build_lib) / "instantgs_metal" / "instantgs_metal.metallib"
        if src_metallib.is_file():
            build_py = self.get_finalized_command("build_py")
            pkg_dir = Path(build_py.get_package_dir("instantgs_metal"))
            pkg_dir.mkdir(parents=True, exist_ok=True)
            self.copy_file(str(src_metallib), str(pkg_dir / "instantgs_metal.metallib"), level=self.verbose)

    def get_output_mapping(self) -> dict[str, str]:
        mapping = dict(super().get_output_mapping())
        if self.inplace:
            src_metallib = Path(self.build_lib) / "instantgs_metal" / "instantgs_metal.metallib"
            if src_metallib.is_file():
                build_py = self.get_finalized_command("build_py")
                dst_metallib = Path(build_py.get_package_dir("instantgs_metal")) / "instantgs_metal.metallib"
                mapping[str(src_metallib)] = str(dst_metallib)
        return mapping

    def get_outputs(self) -> list[str]:
        outputs = list(super().get_outputs())
        src_metallib = Path(self.build_lib) / "instantgs_metal" / "instantgs_metal.metallib"
        if src_metallib.is_file() and str(src_metallib) not in outputs:
            outputs.append(str(src_metallib))
        return outputs


setup(
    ext_modules=[CMakeExtension("instantgs_metal._instantgs_metal")],
    cmdclass={"build_ext": CMakeBuild, "sdist": CMakeSDist},
)
