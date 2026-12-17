// Independent CPU baseline. Rust is a benchmark tool only, not a NEX dependency.
// Cache-friendly i-k-j traversal, binary64, ascending reduction order.
use std::env;
fn main() {
    let args: Vec<String> = env::args().collect();
    assert_eq!(args.len(), 5);
    let dims: Vec<usize> = args[1..].iter().map(|a| a.parse().unwrap()).collect();
    let (m,k,n,exact) = (dims[0],dims[1],dims[2],dims[3]);
    assert!(m>0 && k>0 && n>0 && exact<=1);
    assert!(m<=1_048_576 && k<=1_048_576 && n<=1_048_576);
    assert!(m*k<=1_048_576 && k*n<=1_048_576 && m*n<=1_048_576);
    assert!(m*k*n<=50_000_000);
    let (da,db) = if exact==1 {(8.0,16.0)} else {(7.0,19.0)};
    let a: Vec<f64> = (0..m*k).map(|i| (((i*13)%31) as f64-15.0)/da).collect();
    let b: Vec<f64> = (0..k*n).map(|i| (((i*17)%37) as f64-18.0)/db).collect();
    let mut c = vec![0.0_f64;m*n];
    for (row,out) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (&av,brow) in row.iter().zip(b.chunks_exact(n)) {
            for (dst,&bv) in out.iter_mut().zip(brow.iter()) {*dst += av*bv;}
        }
    }
    assert!(c.iter().all(|v| v.is_finite()));
    println!("NEX-CPU-GEMM/1");
    print!("[");
    for (i,x) in c.iter().enumerate() {
        if i>0 {print!(" ");}
        print!("{}",x);
    }
    println!("]");
    println!("END NEX-CPU-GEMM/1");
}
