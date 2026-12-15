"""Pure shape census, no weights. Published model config pinned as shape data."""
import json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"tools"))
from modern_flow_plan import census,EXPECTED
def main():
    if not __debug__:raise SystemExit("assertions required")
    cfg=dict(EXPECTED,_class_name="Flux2Transformer2DModel")
    raw=json.dumps(cfg).encode();q=census(raw,1024,256)
    assert q["hidden"]==3072 and q["mlp_hidden"]==9216 and q["joint_tokens"]==1280
    f=q["fused_single_input"];assert f["output"]==27648 and f["parameters"]==84934656
    assert f["bf16_bytes"]==169869312 and f["maximum_panel_rows"]==341 and f["minimum_panels"]==82
    assert f["reference_output_fits"] is False and q["compatibility"]=="component-research-only"
    for bad in (dict(cfg,axes_dims_rope=[32]*3),dict(cfg,num_attention_heads=12),dict(cfg,guidance_embeds=0)):
        try:census(json.dumps(bad).encode(),1024,256)
        except ValueError:pass
        else:raise AssertionError("unsupported config accepted")
    print("PASS model geometry, fused projection size, row-panel bounds and explicit incompatibility")
if __name__=="__main__":main()
