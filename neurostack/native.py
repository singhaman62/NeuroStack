"""ctypes bridge. CDLL releases the GIL on native calls."""
import ctypes as c
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
_LIB=None
def library():
    global _LIB
    if _LIB is not None: return _LIB
    ext=".dll" if os.name=="nt" else ".dylib" if sys.platform=="darwin" else ".so"
    path=Path(os.environ.get("VECTORCORE_LIBRARY", ROOT/"build"/("vectorcore"+ext)))
    if not path.exists(): raise RuntimeError("Native library missing: run python build_native.py")
    lib=c.CDLL(str(path))
    fptr=c.POINTER(c.c_float)
    lib.vc_error.restype=c.c_char_p
    lib.vc_create.argtypes=[c.c_size_t,c.c_size_t,c.c_size_t];lib.vc_create.restype=c.c_void_p
    if not hasattr(lib,"vc_create_config"):raise RuntimeError("Native library is outdated: rebuild with python build_native.py")
    lib.vc_create_config.argtypes=[c.c_size_t,c.c_size_t,c.c_size_t,c.c_int];lib.vc_create_config.restype=c.c_void_p
    lib.vc_destroy.argtypes=[c.c_void_p];lib.vc_destroy.restype=None
    lib.vc_upsert.argtypes=[c.c_void_p,c.c_uint64,fptr,c.c_size_t];lib.vc_upsert.restype=c.c_int
    lib.vc_erase.argtypes=[c.c_void_p,c.c_uint64];lib.vc_erase.restype=c.c_int
    lib.vc_search.argtypes=[c.c_void_p,fptr,c.c_size_t,c.c_size_t,c.c_int,c.c_size_t,c.POINTER(c.c_uint64),c.POINTER(c.c_double)]
    lib.vc_search.restype=c.c_int64
    _LIB=lib
    return lib

class NativeIndex:
    def __init__(self, dimension,m=16,ef_construction=100,diversity=None):
        if diversity is None:
            diversity=os.getenv("NEUROSTACK_HNSW_DIVERSITY","0")=="1"
        self.lib=library();self.handle=self.lib.vc_create_config(dimension,m,ef_construction,int(bool(diversity)))
        if not self.handle: raise ValueError(self.lib.vc_error().decode())
    def close(self):
        if self.handle:self.lib.vc_destroy(self.handle);self.handle=None
    def __del__(self):
        if getattr(self,"handle",None): self.close()
    def _check(self,result):
        if result<0:raise ValueError(self.lib.vc_error().decode())
        return result
    def upsert(self,id,vector):
        data=(c.c_float*len(vector))(*vector)
        self._check(self.lib.vc_upsert(self.handle,id,data,len(data)))
    def erase(self,id):return bool(self._check(self.lib.vc_erase(self.handle,id)))
    def search(self,vector,k,approximate=False,ef=64):
        data=(c.c_float*len(vector))(*vector);ids=(c.c_uint64*k)();scores=(c.c_double*k)()
        n=self._check(self.lib.vc_search(self.handle,data,len(data),k,int(approximate),ef,ids,scores))
        return [{"id":int(ids[i]),"score":float(scores[i])} for i in range(n)]
