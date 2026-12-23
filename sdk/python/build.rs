//! Lets `cargo build` link the extension on macOS, where the Python symbols
//! are only found when Python loads it.
fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
