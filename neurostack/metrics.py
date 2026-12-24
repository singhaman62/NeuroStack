"""Small bounded-cardinality Prometheus exposition and recent request traces."""
from collections import Counter, defaultdict, deque
import threading,time
class Metrics:
    buckets=(.001,.005,.01,.025,.05,.1,.25,.5,1,2.5,5,10,30,60,300)
    def __init__(self):
        self.lock=threading.Lock();self.counters=Counter();self.gauges={};self.hist=defaultdict(lambda:[0]*(len(self.buckets)+2));self.traces=deque(maxlen=100)
    def inc(self,name,n=1):
        with self.lock:self.counters[name]+=n
    def gauge(self,name,n):
        with self.lock:self.gauges[name]=n
    def observe(self,name,x):
        with self.lock:
            a=self.hist[name]
            for i,b in enumerate(self.buckets):
                if x<=b:a[i]+=1
            a[-2]+=1;a[-1]+=x
    def trace(self,request_id,operation,status,duration,**fields):
        with self.lock:self.traces.appendleft(dict(request_id=request_id,operation=operation,status=status,duration_ms=round(duration*1000,2),timestamp=time.time(),**fields))
    def snapshot(self):
        with self.lock:return {"counters":dict(self.counters),"gauges":dict(self.gauges),"histograms":{k:{"count":v[-2],"mean_ms":round(v[-1]/v[-2]*1000,2) if v[-2] else 0} for k,v in self.hist.items()},"traces":list(self.traces)}
    def render(self):
        with self.lock:
            lines=[]
            for key,val in sorted(self.counters.items()):lines.extend([f"# TYPE neurostack_{key} counter",f"neurostack_{key} {val}"])
            for key,val in sorted(self.gauges.items()):lines.extend([f"# TYPE neurostack_{key} gauge",f"neurostack_{key} {val}"])
            for key,a in sorted(self.hist.items()):
                n="neurostack_"+key;lines.append(f"# TYPE {n} histogram")
                for b,v in zip(self.buckets,a):lines.append(f'{n}_bucket{{le="{b}"}} {v}')
                lines.extend([f'{n}_bucket{{le="+Inf"}} {a[-2]}',f"{n}_count {a[-2]}",f"{n}_sum {a[-1]}"])
            return "\n".join(lines)+"\n"
