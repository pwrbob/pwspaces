use hashcrab_spaces::pwspaces::CharSet;
use itertools::Itertools;

fn main() {
    let v = vec![CharSet::Upper, CharSet::Upper];
    let mut it = v.iter().map(|y| y.iter()).multi_cartesian_product();

    while let Some(x) = it.next() {
        println!("x= {}", std::str::from_utf8(&x).unwrap());
    }
}
