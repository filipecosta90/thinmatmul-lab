"""One private interpreter. Only the coordinator may request serial samples."""
import gc
import mmap
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import ROOTS, WORK, SLOTS, REVISION, APIS, require  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(slot):
    global np
    require(__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode)
    require(sys.platform == "darwin" and platform.machine() == "arm64")
    require("numpy" not in sys.modules and sys.version_info[:2] == (3, 13))
    require(slot in SLOTS and Path(sys.prefix).resolve() == (WORK/"env").resolve())
    name = slot.split("_")[0]
    root = ROOTS[name]
    pkg = (root/"pkg").resolve(strict=True)
    wheel, = tuple(root.glob("numpy-*.whl"))
    binary, = tuple((pkg/"numpy/_core").glob("_multiarray_umath.*.so"))
    binary = binary.resolve(strict=True)
    digest = sha(binary)
    with zipfile.ZipFile(wheel) as z:
        for path in (binary, pkg/"numpy/__init__.py"):
            key = path.relative_to(pkg).as_posix()
            require(hashlib.sha256(z.read(key)).hexdigest() == sha(path))
    sys.path.insert(0, str(pkg))
    import numpy as np
    core = sys.modules["numpy._core._multiarray_umath"]
    require(Path(np.__file__).resolve() == pkg/"numpy/__init__.py")
    require(Path(core.__file__).resolve() == binary and np.version.git_revision == REVISION)
    require(np.__config__.CONFIG["Build Dependencies"]["blas"]["name"] == "accelerate")
    return dict(binary=digest, wheel=sha(wheel), revision=np.version.git_revision, version=np.__version__)


def storage(shape, order, shift):
    size = 4 * shape[0] * shape[1]
    mem = mmap.mmap(-1,size+512,flags=mmap.MAP_PRIVATE|mmap.MAP_ANON,
                    prot=mmap.PROT_READ|mmap.PROT_WRITE)
    raw = np.frombuffer(mem, dtype="u1")
    off = 128 + (-raw.ctypes.data % 128) + shift
    head = raw[:off]
    tail = raw[off+size:]
    head.fill(169)
    tail.fill(91)
    a = np.ndarray(shape, dtype="f", buffer=raw, offset=off, order=order)
    require(a.ctypes.data % 128 == shift and a.flags.aligned == (shift % 4 == 0))
    return a, (head, tail)


def guard(pair):
    head, tail = pair
    require((head == 169).all() and (tail == 91).all(), "guard changed")


def digest(w):
    return hashlib.sha256(memoryview(w)).hexdigest()


def init(seed, case):
    n,k,x,y,m = case
    require(m in APIS + ("contig","sameC","sameF"))
    require(1 <= n <= 4097 and 1 <= k <= 4097 and 0 <= x < 128 and 0 <= y < 128)
    w, srcguard = storage((n,k), "C", x)
    words = w.view("u4").reshape(-1)
    rng = np.random.default_rng([seed, n, k, 0x321])
    # Stay below 1 MiB of random temporary storage even for a 4096-square W.
    step = 1 << 18
    for start in range(0, words.size, step):
        count = min(step, words.size - start)
        words[start:start+count] = rng.integers(0, 1 << 32, count, dtype="u4")
    special = [0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000, 0x7f800001,
               0xff800001, 0xffc12345, 0x7fc00000, 0x7f7fffff, 0x00800000, 0xff7fffff]
    length = min(words.size, len(special))
    words[:length] = special[:length]
    start_digest = digest(w)
    src = w if m in ("copyF","toF","sameC") else w.T
    order = "F" if m in ("copyF","toF","sameF") else "C"
    dst = dstguard = None
    if m not in ("copy","copyF","contig"):
        dst, dstguard = storage(src.shape, order, y)
        dst.view("u4").fill(0xcccccccc)
    ctx = (w, m, src, dst, order, srcguard, dstguard, start_digest)
    exact(ctx)
    if dst is not None:
        dst.view("u4").fill(0xdddddddd)
    return ctx


def verify(ctx, out):
    w, m, src, dst, order, srcguard, dstguard, before = ctx
    require(out.shape == src.shape and out.dtype == src.dtype and out.flags[order+"_CONTIGUOUS"])
    require(not np.shares_memory(out, src))
    # Integer comparisons are independent of the float assignment under test.
    a, b = src.view("u4"), out.view("u4")
    step = max(1, (1 << 18) // src.shape[1])
    for i in range(0, src.shape[0], step):
        require(np.array_equal(a[i:i+step], b[i:i+step]), "payload changed")
    guard(srcguard)
    if dst is not None:
        guard(dstguard)


def exact(ctx):
    w, m, src, dst, *_ = ctx
    with np.errstate(all="raise"):
        if m == "copy":
            out = w.T.copy()
        elif m == "copyF":
            out = w.copy(order="F")
        elif m == "contig":
            out = np.ascontiguousarray(w.T)
        else:
            np.copyto(dst, src)
            out = dst
    verify(ctx, out)


def sample(ctx, count):
    w, m, src, dst, *_ = ctx
    copyto, contig = np.copyto, np.ascontiguousarray
    tick = time.perf_counter_ns
    process = time.process_time_ns
    c0 = process()
    start = tick()
    if m == "copy":
        for _ in range(count):
            out = w.T.copy()
            del out
    elif m == "copyF":
        for _ in range(count):
            out = w.copy(order="F")
            del out
    elif m == "contig":
        for _ in range(count):
            out = contig(w.T)
            del out
    else:
        for _ in range(count):
            copyto(dst, src)
    wall = tick() - start
    cpu = process() - c0
    return wall, cpu


def emit(data):
    print(json.dumps(data, separators=(",", ":"), allow_nan=False), flush=True)


def worker(slot):
    emit(load(slot))
    gc.collect()
    gc.disable()
    ctx = None
    for line in sys.stdin:
        op, *request = json.loads(line)
        if op == "init":
            require(ctx is None)
            seed, case = request
            ctx = init(seed, case)
            emit(ctx[-1])
        elif op == "sample":
            count, = request
            require(ctx is not None and type(count) is int and 1 <= count <= 2048)
            emit(sample(ctx, count))
        elif op == "release":
            require(ctx is not None)
            if ctx[3] is not None and request[0]:
                verify(ctx, ctx[3])
            exact(ctx)
            require(digest(ctx[0]) == ctx[-1], "source mutated")
            ctx = None
            gc.collect()
            emit(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        else:
            raise ValueError("unexpected command")
    require(ctx is None)


if __name__ == "__main__":
    worker(sys.argv[1])
