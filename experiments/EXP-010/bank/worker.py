"""Child process. Only the coordinator controls which worker may time a sample."""
import gc
import hashlib
import json
from pathlib import Path
import platform
import mmap
import resource
import sys
import time
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import STOCK, FINAL, WORK, CASES, REVISION, SLOTS, COPIES, USES, POOL, methods, require  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(slot):
    global np
    require(sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__, "use -I -B")
    require("numpy" not in sys.modules and platform.machine()=="arm64" and sys.platform=="darwin")
    require(Path(sys.prefix).resolve()==(WORK/"env").resolve() and slot in SLOTS)
    name = slot.split("_")[0]
    root = FINAL if name == "refined" else STOCK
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


def rss():
    # Darwin reports bytes. Other platforms are rejected by load().
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def signed(rng,shape):
    x=rng.random(shape,dtype="f")
    x*=2
    x-=1
    return x


def prepare_dest(weights,mode):
    """Create one anonymous private mapping, with separate dense matrix views."""
    q,n,k=weights.shape
    storage=mmap.mmap(-1,weights.nbytes,flags=mmap.MAP_PRIVATE|mmap.MAP_ANON,
                      prot=mmap.PROT_READ|mmap.PROT_WRITE)
    bank=np.ndarray((q,k,n),dtype="f",buffer=storage)
    if mode=="resident":
        bank.fill(0)
    elif mode=="repeat":
        for i in range(q):
            np.copyto(bank[i],weights[i].T)
    return storage,bank


def exact(w,y):
    require(y.flags.c_contiguous and not np.shares_memory(w,y))
    require(np.array_equal(w.T.view("u4"),y.view("u4")),"different snapshot bytes")


def validate_raw(weights):
    for w in weights:
        y=w.T.copy()
        exact(w,y)
        del y
    for mode in COPIES[2:]:
        storage,bank=prepare_dest(weights,mode)
        for i,w in enumerate(weights):
            np.copyto(bank[i],w.T)
            exact(w,bank[i])
        del bank
        storage.close()


def validate_use(weights,xs):
    q,n,k=weights.shape
    b=xs.shape[2]
    rng=np.random.default_rng([42,b])
    wi=rng.integers(-8,9,(n,k),dtype="i2")
    xi=rng.integers(-8,9,(b,k),dtype="i2")
    target=np.einsum("ij,kj->ik",xi,wi,dtype="i8",optimize=False)
    wf,xf=wi.astype("f"),xi.astype("f")
    for rhs in (wf.T,wf.T.copy()):
        require(np.array_equal(xf@rhs,target),"integer product")
    del wi,xi,wf,xf,rhs
    h=hashlib.sha256()
    changed=signs=ranks=0
    for i,w in enumerate(weights):
        prepared=w.T.copy()
        exact(w,prepared)
        for j,x in enumerate(xs[i]):
            a=x@w.T
            z=x@prepared
            require(np.isfinite(a).all() and np.isfinite(z).all())
            changed+=int(np.count_nonzero(a.view("u4")!=z.view("u4")))
            signs+=int(np.count_nonzero(np.sign(a)!=np.sign(z)))
            ranks+=int(np.count_nonzero(np.argmax(a,axis=1)!=np.argmax(z,axis=1)))
            if j in (0,POOL//2):
                ref=np.einsum("ij,kj->ik",x,w,dtype="d",optimize=False)
                mag=np.einsum("ij,kj->ik",np.abs(x),np.abs(w),dtype="d",optimize=False)
                for answer in (a,z):
                    require((np.abs(answer-ref)<=k*2**-23*mag).all(),"signed FP64 bound")
            h.update(memoryview(a))
            h.update(memoryview(z))
        del prepared
    return dict(output=h.hexdigest(),elements=xs.size,changed=changed,signs=signs,ranks=ranks)


def initialize(case,seed,smoke):
    life,n,k,q,b=case
    if smoke:
        n,k,q=(65,67,2) if life=="raw" else (64,64,2)
    weights=signed(np.random.default_rng([seed,n,k,q,0x684]),(q,n,k))
    xs=None
    facts=dict(weights=digest(weights))
    if life=="raw":
        validate_raw(weights)
    else:
        xs=signed(np.random.default_rng([seed,k,q,b,0x342]),(q,POOL,b,k))
        facts.update(activations=digest(xs),**validate_use(weights,xs))
    require(digest(weights)==facts["weights"])
    return weights,xs,facts


def raw_sample(weights,mode,order):
    tick=time.perf_counter_ns
    external=0
    if mode in COPIES[2:]:
        t=tick()
        storage,bank=prepare_dest(weights,mode)
        external=tick()-t
    before=resource.getrusage(resource.RUSAGE_SELF)
    cpu=time.process_time_ns()
    start=tick()
    setup=0
    if mode=="drop":
        release=0
        for i in order:
            y=weights[i].T.copy()
            t=tick()
            del y
            release+=tick()-t
        end=tick()
        core=end-start-release
    else:
        if mode=="hold":
            bank=[weights[i].T.copy() for i in order]
        else:
            for i in order:
                np.copyto(bank[i],weights[i].T)
        done=tick()
        del bank
        if mode!="hold":
            storage.close()
        end=tick()
        core=done-start
        release=end-done
    cpu=time.process_time_ns()-cpu
    after=resource.getrusage(resource.RUSAGE_SELF)
    return [end-start,cpu,setup,core,release,external,
            after.ru_minflt-before.ru_minflt,after.ru_majflt-before.ru_majflt]


def use_sample(weights,xs,life,mode,order,offset):
    jobs=tuple(tuple(xs[i,(offset+j)%POOL] for j in range(USES)) for i in order)
    tick=time.perf_counter_ns
    copy=mode=="copy"
    before=resource.getrusage(resource.RUSAGE_SELF)
    cpu=time.process_time_ns()
    start=tick()
    if life=="stream":
        setup=release=0
        for i,seq in zip(order,jobs,strict=True):
            t=tick()
            rhs=weights[i].T.copy() if copy else weights[i].T
            setup+=tick()-t
            for x in seq:
                y=x@rhs
                del y
            t=tick()
            del rhs
            release+=tick()-t
        end=tick()
        core=end-start-setup-release
    else:
        bank=([weights[i].T.copy() for i in order] if copy else [weights[i].T for i in order])
        ready=tick()
        if life=="held":
            for i,seq in enumerate(jobs):
                for x in seq:
                    y=x@bank[i]
                    del y
        else:
            for j in range(USES):
                for i,seq in enumerate(jobs):
                    y=seq[j]@bank[i]
                    del y
        done=tick()
        del bank
        end=tick()
        setup=ready-start
        core=done-ready
        release=end-done
    cpu=time.process_time_ns()-cpu
    after=resource.getrusage(resource.RUSAGE_SELF)
    return [end-start,cpu,setup,core,release,0,
            after.ru_minflt-before.ru_minflt,after.ru_majflt-before.ru_majflt]


def emit(data):
    print(json.dumps(data,allow_nan=False,separators=(",",":")),flush=True)


def worker(slot):
    emit(load(slot))
    gc.collect()
    gc.disable()
    case=weights=xs=None
    for line in sys.stdin:
        op,*request=json.loads(line)
        if op=="init":
            seed,raw,smoke=request
            case=tuple(raw)
            require(case in CASES and weights is None)
            weights,xs,facts=initialize(case,seed,smoke)
            emit([facts,rss()])
        elif op=="sample":
            mode,order,offset=request
            require(not smoke and mode in methods(case))
            require(sorted(order)==list(range(len(weights))) and 0<=offset<POOL)
            if case[0]=="raw":
                row=raw_sample(weights,mode,order)
            else:
                row=use_sample(weights,xs,case[0],mode,order,offset)
            emit([row,rss()])
        elif op=="release":
            require(digest(weights)==facts["weights"])
            if xs is not None:
                require(digest(xs)==facts["activations"])
            case=weights=xs=None
            gc.collect()
            emit(rss())
        else:
            raise ValueError("unexpected command")


if __name__=="__main__":
    worker(sys.argv[1])
