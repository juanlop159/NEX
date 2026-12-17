//! Independent optimized Rust baseline for the fixed 8x8 identity workload.
use std::{env, hint::black_box};
type ResultRow = ([f64;3], Vec<f64>, [usize;3], f64);
fn detail(pred:&[f64],target:&[f64],tracks:&[i32],f:usize,k:usize)->ResultRow {
    let stride=192; let n=f*stride;
    assert_eq!(tracks.len(),k*f); assert_eq!(pred.len(),n); assert_eq!(target.len(),n);
    let mut count=[0usize;3];
    for track in tracks.chunks_exact(f) {
        let mut prev=None; let mut gaps=0;
        for (t,&p) in track.iter().enumerate() {
            assert!((-1..64).contains(&p));
            if p<0 {continue}
            count[0]+=1;
            if let Some(s)=prev {if t-s>1 {gaps+=1;count[1]+=1;}}
            prev=Some(t);
        }
        assert!(gaps>0);
    }
    // The benchmark has exactly 64 pixel positions: use a direct bitset.
    // This is a strong specialized baseline, not a simulated slow scan.
    for t in 0..f {
        let mut seen=0u64; let mut visible=0;
        for i in 0..k {
            let p=tracks[i*f+t]; if p<0 {continue}
            let bit=1u64<<(p as u32); assert_eq!(seen&bit,0);
            seen|=bit; count[2]+=visible; visible+=1;
        }
    }
    assert!(count.iter().all(|&x|x>0));
    let d0=(3*count[0]) as f64;let d1=(3*count[1]) as f64;let d2=(3*count[2]) as f64;
    let mut g=vec![0.;n];let mut m=[0.;3];let mut distinct=0.;
    // Match the NEX prefix optimization; do not handicap Rust with
    // repeated earlier-track scans. Fixed geometry bounds this scratch.
    let mut pairs=vec![0usize;f*k];
    let mut visible=vec![0usize;f];
    for i in 0..k {
        let mut prev:Option<(usize,usize)>=None;
        for t in 0..f {
            let p=tracks[i*f+t];if p<0 {continue}
            let base=t*stride+3*p as usize;
            let panel=t*k;let used=visible[t];
            for c in 0..3 {
                let a=base+c;let e=pred[a]-target[a];assert!(e.abs()<=1e6);
                m[0]+=e*e/d0;g[a]+=e/d0;
                if let Some((s,previous_base))=prev {
                    if t-s>1 {
                        let b=previous_base+c;
                        let d=e-(pred[b]-target[b]);assert!(d.abs()<=2e6);
                        m[1]+=d*d/d1;let q=1.5*d/d1;g[a]+=q;g[b]-=q;
                    }
                }
                for &offset in &pairs[panel..panel+used] {
                    let b=offset+c;let td=target[a]-target[b];let d=(pred[a]-pred[b])-td;
                    assert!(d.abs()<=2e6 && td.abs()<=1e6);
                    distinct+=td*td/d2;m[2]+=d*d/d2;let q=2.5*d/d2;
                    g[a]+=q;g[b]-=q;
                }
            }
            pairs[panel+used]=base;
            visible[t]=used+1;
            prev=Some((t,base));
        }
    }
    (m,g,count,distinct)
}
fn main(){
    let args:Vec<usize>=env::args().skip(1).map(|x|x.parse().unwrap()).collect();
    assert_eq!(args.len(),4);
    let (f,k,repeats,mode)=(args[0],args[1],args[2],args[3]);
    assert!((3..=64).contains(&f)&&(2..=32).contains(&k)&&(1..=8).contains(&repeats)&&mode<=1);
    let n=f*192;
    let tracks:Vec<i32>=(0..k).flat_map(|i|(0..f).map(move|t|
        if t==0||t==f-1||(t>1&&(mode==1||(t+i)%3==0)){((i+3*t)%64) as i32}else{-1})).collect();
    let target:Vec<f64>=(0..n).map(|i|((i*19%101) as f64-50.)/64.).collect();
    let pred:Vec<f64>=target.iter().enumerate().map(|(i,x)|x+((i*11%29) as f64-14.)/128.).collect();
    let mut r=detail(black_box(&pred),black_box(&target),black_box(&tracks),f,k);
    let mut checksum=r.1[0]+r.0[0];
    for i in 1..repeats {
        r=detail(black_box(&pred),black_box(&target),black_box(&tracks),f,k);
        checksum=checksum+r.1[i*17%n]+r.0[i%3];
        black_box(checksum);
    }
    println!("{{\"schema\":\"nex-video-identity-bench/1\",\"metrics\":{:?},\"grad\":{:?},\"counts\":{:?},\"distinct\":{},\"checksum\":{}}}",r.0,r.1,r.2,r.3,checksum);
}
