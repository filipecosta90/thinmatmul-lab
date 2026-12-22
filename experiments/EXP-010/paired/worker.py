"""Child process. Only the coordinator controls which worker may time a sample."""
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import BUILD, WORK, CASES, REVISION, SLOTS, methods, iterations, require  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(slot):
    global np
    require(sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__, "use -I -B")
    require("numpy" not in sys.modules and platform.machine()=="arm64")
    require(Path(sys.prefix).resolve()==(WORK/"env").resolve() and slot in SLOTS)
    name = slot.split("_")[0]
    root = BUILD/name
    pkg = (root/"pkg").resolve(strict=True)
    wheel, = tuple(root.glob("numpy-*.whl"))
    binary, = tuple((pkg/"numpy/_core").glob("_multiarray_umath.*.so"))
    binary = binary.resolve(strict=True)
    key = binary.relative_to(pkg).as_posix()
    digest = sha(binary)
    with zipfile.ZipFile(wheel) as z:
        require(hashlib.sha256(z.read(key)).hexdigest()==digest)
        require(hashlib.sha256(z.read("numpy/__init__.py")).hexdigest()==sha(pkg/"numpy/__init__.py"))
    sys.path.insert(0,str(pkg))
    import numpy as np
    ext = sys.modules["numpy._core._multiarray_umath"]
    require(Path(np.__file__).resolve()==pkg/"numpy/__init__.py")
    require(Path(ext.__file__).resolve()==binary and np.version.git_revision==REVISION)
    require(np.__config__.CONFIG["Build Dependencies"]["blas"]["name"]=="accelerate")
    return dict(binary=digest,wheel=sha(wheel),revision=np.version.git_revision,version=np.__version__)


def digest(x):
    require(x.flags.c_contiguous)
    return hashlib.sha256(memoryview(x)).hexdigest()


def special(n,k,rng):
    # Include quiet/signaling NaNs, signed zeros, infinities, extreme and subnormal bits.
    bits = rng.integers(0,2**32,(n,k),dtype="u4")
    bits.flat[:12] = [0,2**31,1,0x80000001,0x7f800000,0xff800000,0x7f800001,
                      0xffc12345,0x7fc00000,0x7f7fffff,0x00800000,0xff7fffff]
    return bits.view("f")


def copy_operands(w,m):
    src = w.T
    where = None
    if m in ("toF","copyF","sameC"):
        src = w
    elif m=="float64":
        src = w.view("u4").astype("d").T
    elif m=="negative":
        src = src[::-1]
    elif m=="padded":
        temp = np.empty((len(w),w.shape[1]+1),dtype="f")
        temp[:,:-1] = w
        src = temp[:,:-1].T
    elif m=="swapped":
        src = src.view(">f4")
    elif m=="unaligned":
        temp = np.empty(w.nbytes+1,dtype="u1")
        temp[1:] = w.view("u1").reshape(-1)
        src = temp[1:].view("f").reshape(w.shape).T
        require(not src.flags.aligned)
    elif m=="masked":
        where = np.arange(len(w))%3!=0
    dst = None
    if m not in ("copy","contig","copyF"):
        dst = np.empty(src.shape,dtype=src.dtype,order="F" if m in ("toF","sameF") else "C")
        dst.view("u8" if src.itemsize==8 else "u4").fill(0)
    return src,dst,where


def one_copy(w,m,src,dst,mask):
    if m=="copy":
        return w.T.copy()
    if m=="contig":
        return np.ascontiguousarray(w.T)
    if m=="copyF":
        return w.copy(order="F")
    if m=="masked":
        np.copyto(dst,src,where=mask)
    else:
        np.copyto(dst,src)
    return dst


def exact(w,m,args):
    src,dst,mask = args
    y = one_copy(w,m,*args)
    expected = src.view("u8" if src.itemsize==8 else "u4")
    if mask is not None:
        expected = np.where(mask,expected,0)
    require(y.dtype==src.dtype and not np.shares_memory(y,src))
    require(y.flags.f_contiguous if m in ("toF","sameF","copyF") else y.flags.c_contiguous)
    require(np.array_equal(y.view(expected.dtype),expected), "wrong copy bits")


def copy_sample(w,m,args,count):
    src,dst,mask = args
    copyto,contig = np.copyto,np.ascontiguousarray
    tick = time.perf_counter_ns
    cpu = time.process_time_ns()
    start = tick()
    if m=="copy":
        for _ in range(count):
            y = w.T.copy()
            del y
    elif m=="copyF":
        for _ in range(count):
            y = w.copy(order="F")
            del y
    elif m=="contig":
        for _ in range(count):
            y = contig(w.T)
            del y
    elif m=="masked":
        for _ in range(count):
            copyto(dst,src,where=mask)
    else:
        for _ in range(count):
            copyto(dst,src)
    end = tick()
    return [end-start,time.process_time_ns()-cpu]


def use_inputs(b,rng,small):
    n = 64 if small else 768
    wi = rng.integers(-8,9,(n,n),dtype="i2")
    xi = rng.integers(-8,9,(b,n),dtype="i2")
    gold = np.einsum("ij,kj->ik",xi,wi,dtype="i8",optimize=False)
    x,w = xi.astype("f"),wi.astype("f")
    for rhs in (w.T,w.T.copy(),np.ascontiguousarray(w.T)):
        require(np.array_equal(x@rhs,gold),"integer product")
    w = rng.random((n,n),dtype="f")*2-1
    xs = rng.random((8 if small else 128,b,n),dtype="f")*2-1
    require(w.dtype==xs.dtype==np.float32)
    snap = w.T.copy()
    contiguous = np.ascontiguousarray(w.T)
    require(np.array_equal(snap.view("u4"),w.T.view("u4")))
    require(np.array_equal(contiguous.view("u4"),w.T.view("u4")))
    hasher = hashlib.sha256()
    changed = signs = ranks = 0
    for i,x in enumerate(xs):
        a = x@w.T
        z = x@snap
        require(np.isfinite(a).all() and np.isfinite(z).all())
        require(np.array_equal((x@contiguous).view("u4"),z.view("u4")),"different dense results")
        changed += int(np.count_nonzero(a.view("u4")!=z.view("u4")))
        signs += int(np.count_nonzero(np.sign(a)!=np.sign(z)))
        ranks += int(np.count_nonzero(np.argmax(a,axis=1)!=np.argmax(z,axis=1)))
        if i%16==0:
            ref = np.einsum("ij,kj->ik",x,w,dtype="d",optimize=False)
            mag = np.einsum("ij,kj->ik",np.abs(x),np.abs(w),dtype="d",optimize=False)
            for y in (a,z):
                require((np.abs(y-ref)<=n*2**-23*mag).all())
        hasher.update(memoryview(a))
        hasher.update(memoryview(z))
    accuracy = dict(elements=xs.size,changed=changed,signs=signs,ranks=ranks)
    return w,tuple(xs),(digest(w),digest(xs),hasher.hexdigest(),accuracy)


def use_sample(w,xs,m,offset):
    jobs = tuple(xs[(offset+i)%len(xs)] for i in range(8))
    tick = time.perf_counter_ns
    cpu = time.process_time_ns()
    start = tick()
    rhs = None
    if m=="view":
        rhs=w.T
    elif m=="copy":
        rhs=w.T.copy()
    elif m=="contig":
        rhs=np.ascontiguousarray(w.T)
    ready = tick()
    if m=="literal":
        for x in jobs:
            y=x@w.T
            del y
    else:
        for x in jobs:
            y=x@rhs
            del y
    done = tick()
    del rhs
    end = tick()
    return [end-start,time.process_time_ns()-cpu,ready-start,done-ready,end-done]


def emit(data):
    print(json.dumps(data,allow_nan=False,separators=(",",":")),flush=True)


def worker(slot):
    emit(load(slot))
    gc.collect()
    gc.disable()
    case = w = args = xs = None
    for line in sys.stdin:
        op,*request = json.loads(line)
        if op=="init":
            seed,raw,small = request
            case = tuple(raw)
            require(case in CASES and w is None)
            kind,n,k = case
            rng = np.random.default_rng([seed,n,k,0x1548])
            if kind=="copy":
                w = special(n,k,rng)
                facts = (digest(w),)
            else:
                w,xs,facts = use_inputs(n,rng,small)
            emit(facts)
        elif op=="prepare":
            m, = request
            require(case[0]=="copy" and m in methods(case) and args is None)
            args = copy_operands(w,m)
            exact(w,m,args)
            emit(True)
        elif op=="sample":
            m,offset = request
            require(not small and m in methods(case))
            if case[0]=="copy":
                emit(copy_sample(w,m,args,iterations(case,m)))
            else:
                emit(use_sample(w,xs,m,offset))
        elif op=="finish":
            if case[0]=="copy":
                if args[1] is not None and not small:
                    # Check the final timed preallocated output before overwriting it.
                    src,dst,mask = args
                    expected = src.view("u8" if src.itemsize==8 else "u4")
                    if mask is not None:
                        expected = np.where(mask,expected,0)
                    require(np.array_equal(dst.view(expected.dtype),expected),"timed output")
                    del src,dst,mask,expected
                exact(w,m,args)
                args = None
            emit(True)
        elif op=="release":
            require(digest(w)==facts[0],"source mutation")
            case = w = xs = args = None
            emit(True)
        else:
            raise ValueError("unexpected command")


if __name__=="__main__":
    worker(sys.argv[1])
