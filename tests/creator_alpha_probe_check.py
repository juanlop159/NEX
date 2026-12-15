"""Verify probe asset hashes, actual tokenizer stream contract and zero denoising."""
import pathlib,tempfile
from unittest.mock import patch
from creator_alpha_check import fixture,fake_assets,refused
import vision
import creator_alpha_probe as probe
from vision_io import sha
def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);_,raw,spec,a=fixture(d)
        job=d/"project.json";job.write_bytes(raw)
        with fake_assets(),patch.object(probe,"capabilities",return_value={"available":False,"missing":{"vision_affine":{"actual":-1,"expected":10}}}),patch.multiple(probe,WEIGHTS={"weight":sha(b"asset")},TOKENIZER={"vocab":sha(b"asset")}):
            r=probe.probe(job,a.nex,d,d)
            assert r["status"]=="assets-and-tokenizer-verified" and r["inference_executed"] is False
            assert r["inference_capabilities"]["available"] is False
            assert r["prompt_tokens"]=={"positive":1,"negative":1}
            assert r["project_sha256"]==spec["project_sha256"] and r["total_unet_calls"]==48
            assert r["weights"]["weight"]=={"sha256":sha(b"asset"),"bytes":5}
            (d/"weight").write_bytes(b"wrong")
            refused(probe.probe,job,a.nex,d,d)
            assert not a.out.exists()
    print("PASS creator alpha probe: hashes, tokenizer boundaries, no inference")
if __name__=="__main__":main()
