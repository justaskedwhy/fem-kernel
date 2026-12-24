//! Writes the generated files of the fixture pack again:
//! `cargo run -p fem-fixtures --example fixtures`. A test of the crate fails
//! when the files and their sources differ.

use std::path::Path;
use std::sync::Arc;

use fem_shm::{Allocator, NoopHook};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    let alloc = Allocator::new(Arc::new(NoopHook));
    for m in &fem_fixtures::MESHES {
        let raw = fem_fixtures::generate(m.name).ok_or("a mesh without a recipe")?;
        let file = data.join("meshes").join(format!("{}.pxfb", m.name));
        fem_pxf::bin::write(&raw.object(&alloc)?, &file)?;
    }
    let systems = serde_json::to_string(&fem_fixtures::systems::generate())?;
    std::fs::write(data.join("systems.json"), systems + "\n")?;
    Ok(())
}
