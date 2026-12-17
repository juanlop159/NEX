"""Resolve a natural-text sequence job to stable NEX token IDs before rendering.
Only the NEX tokenizer encodes text; Python retains the original job and hashes.
No checkpoint access and no network requests.
"""
from sd15_prompt_input import tokenize_prompt

def resolve_job(job,exe,prompt,negative,vocab,merges,timeout):
    assert isinstance(job,dict)
    flag=job.get("prompt_files",0)
    assert type(flag) is int and flag in (0,1)
    if not flag:
        assert all(p is None for p in (prompt,negative,vocab,merges)), "text inputs require prompt_files=1"
        assert "positive_ids" in job and "negative_ids" in job
        return job,None
    assert "positive_ids" not in job and "negative_ids" not in job,"ambiguous token source"
    assert all(p is not None for p in (prompt,vocab,merges)),"prompt, pinned vocab and merges required"
    pos,neg,proof=tokenize_prompt(exe,prompt,negative,vocab,merges,timeout)
    resolved=dict(job)
    del resolved["prompt_files"]
    resolved.update(positive_ids=pos,negative_ids=neg)
    return resolved,dict(original_job=job,**proof)
