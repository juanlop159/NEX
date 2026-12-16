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
