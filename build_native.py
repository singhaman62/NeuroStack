"""Build the native engine using the system C++ compiler (no Python binding dependency)."""
import os, pathlib, shutil, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parent
BUILD = ROOT / "build"
def build(test=False):
    BUILD.mkdir(exist_ok=True)
    if os.name == "nt" and not shutil.which("g++"):
        raise SystemExit("Use WSL2 Ubuntu or install MinGW-w64 g++ on PATH.")
    cxx = os.getenv("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx: raise SystemExit("Install g++ or clang++ first.")
    common = [cxx, "-std=c++20", "-O3", "-pthread", "-I", str(ROOT/"vectorcore/include")]
    core = str(ROOT/"vectorcore/src/vectorcore.cpp")
    suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    out = BUILD / ("vectorcore" + suffix)
    subprocess.run(common + ["-dynamiclib" if sys.platform=="darwin" else "-shared", "-fPIC", core, str(ROOT/"vectorcore/src/c_api.cpp"), "-o", str(out)], check=True)
    if test:
        exe=BUILD/("vectorcore_tests.exe" if os.name=="nt" else "vectorcore_tests")
        subprocess.run(common+[core,str(ROOT/"vectorcore/tests/test_index.cpp"),"-o",str(exe)],check=True)
        subprocess.run([str(exe)],check=True)
    print(f"Native library: {out}")
if __name__=="__main__": build("--test" in sys.argv)
