use itertools::Itertools;
use pwspaces::CharSet;

fn main() {
    let v = [CharSet::Upper, CharSet::Upper];
    let it = v.iter().map(|y| y.iter()).multi_cartesian_product();

    for x in it {
        println!("x= {}", std::str::from_utf8(&x).unwrap());
    }
}
