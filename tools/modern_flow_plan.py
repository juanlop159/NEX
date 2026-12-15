"""Weight-free shape census for the public Klein 4B transformer configuration.
No checkpoint conversion, inference, download, or complete-model compatibility claim.
"""
import argparse,json,math,pathlib
from vision_io import parse,read,require,emit,sha
EXPECTED={"attention_head_dim":128,"axes_dims_rope":[32,32,32,32],"eps":1e-6,
          "guidance_embeds":False,"in_channels":128,"joint_attention_dim":7680,
          "mlp_ratio":3.0,"num_attention_heads":24,"num_layers":5,"num_single_layers":20,
          "out_channels":None,"patch_size":1,"rope_theta":2000,"timestep_guidance_channels":256}
def census(raw,visual_tokens,text_tokens):
    c=parse(raw);require(type(c) is dict and c.get("_class_name")=="Flux2Transformer2DModel","not a declared Flux2 config")
    for key,v in EXPECTED.items():
        require(key in c and type(c[key]) is type(v) and c[key]==v,"unsupported configuration field "+key)
    require(type(visual_tokens) is int and 1<=visual_tokens<=4096 and type(text_tokens) is int and 1<=text_tokens<=4096,"invalid sequence")
    d=c["attention_head_dim"]*c["num_attention_heads"];h=int(d*c["mlp_ratio"]);n=visual_tokens+text_tokens;hd=c["attention_head_dim"]
    fused=3*d+2*h
    def entry(di,co):
        return dict(input=di,output=co,parameters=di*co,bf16_bytes=2*di*co,
                    maximum_panel_rows=1048576//di,minimum_panels=math.ceil(co/(1048576//di)),
                    output_elements=n*co,reference_output_fits=n*co<=1048576)
    return dict(schema="nex-modern-flow-plan/1",config_sha256=sha(raw),model="FLUX.2-klein-4B",hidden=d,head_dim=hd,mlp_hidden=h,
                visual_tokens=visual_tokens,text_tokens=text_tokens,joint_tokens=n,
                double_blocks=c["num_layers"],single_blocks=c["num_single_layers"],rotary_axes=c["axes_dims_rope"],
                fused_single_input=entry(d,fused),single_output=entry(d+h,d),
                joint_attention_macs=2*n*n*d,one_stream_fp64_bytes=8*n*d,rotary_fp64_bytes=8*n*hd,
                dense_score_fp64_bytes=8*c["num_attention_heads"]*n*n,
                vision_query_tile_fp64_bytes=8*min(64,n)*n,
                blockers=["full checkpoint name/shard mapping","large activation/tensor capacity",
                          "model-specific position IDs and scheduler","text encoder","image latent codec",
                          "full pretrained parity and real-device profiling"],
                compatibility="component-research-only")
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("config",type=pathlib.Path)
    p.add_argument("--visual-tokens",type=int,required=True);p.add_argument("--text-tokens",type=int,required=True);a=p.parse_args()
    try:emit("modern_flow_plan",**census(read(a.config,16384),a.visual_tokens,a.text_tokens))
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError) as exc:emit("error",detail=str(exc));return 1
    return 0
if __name__=="__main__":raise SystemExit(main())
