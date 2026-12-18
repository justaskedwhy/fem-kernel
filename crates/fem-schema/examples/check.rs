//! `cargo run -p fem-schema --example check -- problem.toml`
//! Prints every problem in a problem file, compiler style (D-070).

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: check <problem.toml>");
    let text = std::fs::read_to_string(&path).expect("read file");
    match fem_schema::check_toml::<fem_schema::ProblemFile>(&path, &text) {
        Ok(_) => println!("{path}: ok"),
        Err(d) => {
            print!("{}", d.render(&path, &text));
            std::process::exit(1);
        }
    }
}
