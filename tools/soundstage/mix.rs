// Standalone optimized Rust reference. No dependencies beyond std.
use std::{env, hint::black_box, time::Instant};

const FRAMES: usize = 14 * 48000;
fn mix(clip: &[f64], events: &[(usize, f64, f64)]) -> Vec<f64> {
    let mut out = vec![0.; FRAMES * 2];
    for &(start, left, right) in events {
        let dst = &mut out[start*2..];
        for (p, src) in dst.chunks_exact_mut(2).zip(clip.chunks_exact(2)) {
            if cfg!(fused) {
                p[0] = src[0].mul_add(left, p[0]);
                p[1] = src[1].mul_add(right, p[1]);
            } else {
                p[0] += src[0] * left;
                p[1] += src[1] * right;
            }
        }
    }
    out
}
fn main() {
    let repeats: usize = env::args().nth(1).unwrap().parse().unwrap();
    let clip: Vec<f64> = (0..48000).map(|i| ((i*37 % 1024) as f64-512.)/2048.).collect();
    let events: Vec<_> = (0..128).map(|j| ((j*25793)%FRAMES,
        (j%11) as f64/32., (j%7) as f64/32.)).collect();
    for _ in 0..repeats {
        let t = Instant::now();
        let y = black_box(mix(black_box(&clip),black_box(&events)));
        println!("{}", t.elapsed().as_secs_f64());
        // Fourteen seconds of signed 16-bit PCM, little endian, as in the NEX benchmark.
        if repeats == 1 {
            let mut bytes = Vec::with_capacity(y.len()*2);
            for v in y { bytes.extend_from_slice(&((v.clamp(-1.,1.)*32767.).round() as i16).to_le_bytes()); }
            std::fs::write("ref.pcm",bytes).unwrap();
        }
    }
}
