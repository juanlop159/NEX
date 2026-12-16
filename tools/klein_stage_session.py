"""Bounded in-process asset audit reuse for an explicitly authorized stage batch.

No persisted trust, hash cache, or automatic re-audit after a mutation.
The caller must use a trusted local filesystem and immutable assets.
"""
class AssetSession:
    def __init__(self,directory,manifest,source,audit,unchanged):
        self.directory=directory
        self.manifest=manifest
        self.source=source
        self.audit=audit
        self.unchanged=unchanged
        self.snapshot=None
        self.directory_real=None
        self.source_real=None
        self.audits=0

    def check(self):
        if self.snapshot is None:raise ValueError("asset session not audited")
        paths,before,_=self.snapshot
        if self.directory.resolve(strict=True)!=self.directory_real or self.source.resolve(strict=True)!=self.source_real:
            raise ValueError("asset root or VAE source changed during batch")
        for name,path in paths.items():
            if (self.directory_real/name).resolve(strict=True)!=path:
                raise ValueError("asset path changed during batch: "+name)
        self.unchanged(before)

    def get(self):
        if self.snapshot is None:
            self.directory_real=self.directory.resolve(strict=True)
            self.source_real=self.source.resolve(strict=True)
            self.snapshot=self.audit(self.directory_real,self.manifest,self.source_real)
            self.audits+=1
        self.check()
        return self.snapshot


def run_batch(max_stages,session,step):
    """Caller holds the job lock; stop at completion, refusal or failure."""
    if type(max_stages) is not int or not 1<=max_stages<=6:
        raise ValueError("batch stage count must be 1..6")
    results=[]
    for _ in range(max_stages):
        result=step()
        results.append({k:result[k] for k in ("state","completed","stage","metrics") if k in result})
        if result["state"]!="paused":break
    return dict(result,batch=dict(max_stages=max_stages,full_asset_audits=session.audits,results=results))
