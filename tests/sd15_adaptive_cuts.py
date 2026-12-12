"""Opt-in host dispatch of the NEX offline cut planner.
No neural arithmetic here. A budget change may replan at a committed cut."""
import json,pathlib,subprocess,tempfile
from decimal import Decimal

def exact_count(v,limit):
    assert type(v) in (int,Decimal)
    if type(v) is Decimal: assert v.is_finite()
    assert 0<=v<=limit and v==int(v)
    return int(v)

def parse_plan(raw,start,max_stages,max_mac,max_values):
    p=json.loads(raw,parse_float=Decimal)
    assert p["schema"]=="nex-sd-cut-plan/1"
    assert p["feasible"] in (0,1)
    assert p["feasible"]==1,"no checkpoint schedule fits the requested budgets"
    rows=p["segments"]
    assert len(rows)==p["commits"] and len(rows)<=32
    targets={}; mac=fields=0; at=start
    for row in rows:
        assert len(row)==3 and type(row[0]) is int
        end=row[0]; cost=exact_count(row[1],max_mac); size=exact_count(row[2],max_values)
        assert at<end<=min(32,at+max_stages)
        assert 0<=cost<=max_mac and 1<=size<=max_values
        targets[at]=end; at=end; mac+=cost; fields+=size
    assert at==32 and mac==exact_count(p["total_mac_upper"],32*max_mac)
    assert fields==exact_count(p["total_snapshot_values"],32*max_values)
    return targets

class AdaptiveCuts:
    def __init__(self,exe,root,side,max_stages,max_mac,max_values,timeout):
        assert side in (8,16) and 1<=max_stages<=8
        assert 1<=max_mac<=100000000000 and 1<=max_values<=4194304 and timeout>0
        self.exe=pathlib.Path(exe).resolve()
        self.tool=pathlib.Path(root).resolve()/"tools/creator_sd15_cut_plan.nex"
        self.side=side; self.max_stages=max_stages
        self.max_mac=max_mac; self.max_values=max_values; self.timeout=timeout
        self.cache={}

    def plan(self,positions,start):
        assert 1<=positions<=77 and 0<=start<=32
        key=(positions,start)
        if key not in self.cache:
            args=(self.side,positions,start,self.max_stages,self.max_mac,self.max_values)
            with tempfile.TemporaryDirectory(prefix="nex-cut-plan-") as d:
                r=subprocess.run([str(self.exe),"run",str(self.tool),*map(str,args)],
                    cwd=d,capture_output=True,text=True,timeout=self.timeout)
                assert r.returncode==0,("NEX cut planner failed",r.stderr)
                assert len(r.stdout)<=65536
            targets=parse_plan(r.stdout,start,self.max_stages,self.max_mac,self.max_values)
            self.cache[key]=targets
            # A suffix of an optimal path is optimal under additive costs.
            for at in targets:
                self.cache[(positions,at)]={i:j for i,j in targets.items() if i>=at}
        return self.cache[key]

    def target(self,positions,start):
        assert start<32
        return self.plan(positions,start)[start]

def next_target(cuts,positions,start,max_stages):
    assert 0<=start<32
    end=min(start+max_stages,32) if cuts is None else cuts.target(positions,start)
    assert type(end) is int and start<end<=min(32,start+max_stages)
    return end
