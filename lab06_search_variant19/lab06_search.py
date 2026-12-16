
import argparse, bisect, random, statistics, time, csv
from pathlib import Path
import matplotlib.pyplot as plt

SIZES=[1000,3000,10000,30000,100000]
REPEATS=5
N_KEYS=200

def linear_search(a,key):
    c=0
    for i,x in enumerate(a):
        c+=1
        if x==key: return i,c
    return -1,c

def binary_search(a,key):
    lo,hi=0,len(a)-1
    c=0
    while lo<=hi:
        mid=(lo+hi)//2
        c+=1
        if a[mid]==key: return mid,c
        c+=1
        if a[mid]<key: lo=mid+1
        else: hi=mid-1
    return -1,c

def interpolation_search(a,key):
    if not a: return -1,0
    lo,hi=0,len(a)-1
    c=0
    while lo<=hi:
        c+=1
        if key<a[lo]: return -1,c
        c+=1
        if key>a[hi]: return -1,c
        c+=1
        if a[lo]==a[hi]:
            c+=1
            return (lo,c) if a[lo]==key else (-1,c)
        pos=lo+((key-a[lo])*(hi-lo))//(a[hi]-a[lo])
        pos=max(lo,min(pos,hi))
        c+=1
        if a[pos]==key: return pos,c
        c+=1
        if a[pos]<key: lo=pos+1
        else: hi=pos-1
    return -1,c

ALGS=[("linear",linear_search),("binary",binary_search),("interpolation",interpolation_search)]

def make_dataset(n,dist,rng):
    if dist=="uniform": return sorted(rng.randint(0,10*n) for _ in range(n))
    return sorted(int(rng.expovariate(1.0/1000.0)) for _ in range(n))

def pick_keys(a,rng,count,present):
    if present: return [a[rng.randrange(len(a))] for _ in range(count)]
    have=set(a); hi=(a[-1] if a else 0)+2; keys=[]
    while len(keys)<count:
        k=rng.randint(-hi,hi)
        if k not in have: keys.append(k)
    return keys

def self_check():
    arrays=[[],[7],[1,3,3,5,8,13,21],[4,4,4,4],[0,2,4,6,8]]
    for name,fn in ALGS:
        assert fn([],1)==(-1,0)
        assert fn([7],7)[0]==0 and fn([7],3)[0]==-1
        for a in arrays:
            for k in range(-2,24):
                idx,c=fn(a,k); j=bisect.bisect_left(a,k)
                found=j<len(a) and a[j]==k
                assert (idx!=-1 and a[idx]==k)==found, (name,a,k,idx)
        if name=="linear": assert fn([1,3,3,5],3)[0]==1
    rng=random.Random(0)
    for _ in range(500):
        a=sorted(rng.randint(-50,50) for _ in range(rng.randint(0,60)))
        k=rng.randint(-60,60); j=bisect.bisect_left(a,k)
        found=j<len(a) and a[j]==k
        for name,fn in ALGS:
            idx,c=fn(a,k)
            assert (idx!=-1 and a[idx]==k)==found
            if name=="linear" and found: assert idx==a.index(k)
    print("self_check: OK — границы, дубликаты и 500 случайных массивов")

def bench(fn,a,keys):
    for k in keys: fn(a,k)
    ts=[]
    for _ in range(REPEATS):
        t=time.perf_counter()
        for k in keys: fn(a,k)
        ts.append(time.perf_counter()-t)
    return statistics.median(ts)

def run(seed,out):
    rng=random.Random(seed); rows=[]
    for dist in ("uniform","exponential"):
        print("\\nРаспределение:",dist)
        for n in SIZES:
            a=make_dataset(n,dist,rng)
            for present in (True,False):
                keys=pick_keys(a,rng,N_KEYS,present)
                label="present" if present else "absent"
                for name,fn in ALGS:
                    if name=="linear" and n>30000: continue
                    cm=statistics.mean(fn(a,k)[1] for k in keys)
                    tm=bench(fn,a,keys)
                    row=dict(distribution=dist,n=n,keys=label,algorithm=name,
                             mean_comparisons=cm,median_seconds=tm)
                    rows.append(row)
                    print(f"n={n:>6} {label:<7} {name:<13} comparisons={cm:9.2f} time={tm:.6f}s")
    with (out/"lab06_benchmark.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for dist in ("uniform","exponential"):
        for metric,ylabel,suffix in [
            ("mean_comparisons","Среднее число сравнений","comparisons"),
            ("median_seconds","Медианное время, с","time")]:
            plt.figure(figsize=(9,5))
            for name in ("linear","binary","interpolation"):
                sub=[r for r in rows if r["distribution"]==dist and r["algorithm"]==name]
                if sub: plt.plot([r["n"] for r in sub],[r[metric] for r in sub],marker="o",label=name)
            plt.xscale("log")
            if suffix=="time": plt.yscale("log")
            plt.xlabel("Размер массива n"); plt.ylabel(ylabel)
            plt.title(f"{ylabel}: {dist}"); plt.grid(True,which="both",alpha=.3)
            plt.legend(); plt.tight_layout()
            plt.savefig(out/f"lab06_{suffix}_{dist}.png",dpi=150); plt.close()
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--variant",type=int,required=True)
    p.add_argument("--out",default="lab06_results")
    args=p.parse_args()
    d=Path(args.out); d.mkdir(parents=True,exist_ok=True)
    print(f"Вариант {args.variant}; seed={30+args.variant}")
    self_check()
    run(30+args.variant,d)
    print("Готово:",d.resolve())
