// Independent repeated GEMM baseline; Rust is not a NEX runtime dependency.
use std::env;
use std::hint::black_box;
use std::io::{self, Write, BufWriter};

fn main() {
    let args: Vec<String> = env::args().collect();
    assert_eq!(args.len(), 6);
    let dims: Vec<usize> = args[1..].iter().map(|a| a.parse().unwrap()).collect();
    let (m,k,n,exact,repeats) = (dims[0],dims[1],dims[2],dims[3],dims[4]);
    assert!(m>0 && k>0 && n>0 && exact<=1 && (1..=32).contains(&repeats));
    assert!(m<=1_048_576 && k<=1_048_576 && n<=1_048_576);
    assert!(m*k<=1_048_576 && k*n<=1_048_576 && m*n<=1_048_576);
    assert!(m*k*n<=50_000_000);
    let (da,db) = if exact==1 {(8.0,16.0)} else {(7.0,19.0)};
    let a: Vec<f64> = (0..m*k).map(|i| (((i*13)%31) as f64-15.0)/da).collect();
    let b: Vec<f64> = (0..k*n).map(|i| (((i*17)%37) as f64-18.0)/db).collect();
    let mut out = Vec::new();
    let mut check = 0.0;
    for step in 0..repeats {
        let mut c = vec![0.0_f64;m*n];
        for (row,dst_row) in black_box(&a).chunks_exact(k).zip(c.chunks_exact_mut(n)) {
            for (&av,brow) in row.iter().zip(black_box(&b).chunks_exact(n)) {
                for (dst,&bv) in dst_row.iter_mut().zip(brow.iter()) {*dst += av*bv;}
            }
        }
        assert!(black_box(&c).iter().all(|v| v.is_finite()));
        check += c[(step*17)%c.len()];
        out = c;
    }
    let stdout=io::stdout();
    let mut w=BufWriter::new(stdout.lock());
    writeln!(w,"NEX-CPU-GEMM-BATCH/1").unwrap();
    writeln!(w,"{}",check).unwrap();
    write!(w,"[").unwrap();
    for (i,x) in out.iter().enumerate() {
        if i>0 {write!(w," ").unwrap();}
        write!(w,"{}",x).unwrap();
    }
    writeln!(w,"]\nEND NEX-CPU-GEMM-BATCH/1").unwrap();
    w.flush().unwrap();
}
