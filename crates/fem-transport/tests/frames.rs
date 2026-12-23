//! The recorded frames in `schemas/examples/frames`, which both SDKs read too:
//! every reader must find the same messages in the same bytes.

use std::path::Path;

use fem_transport::{Message, frame};
use serde_json::Value;

const MAX: usize = 16 << 20;

fn read(name: &str) -> Vec<u8> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/examples/frames");
    std::fs::read(dir.join(name)).unwrap()
}

#[test]
fn recorded_frames() {
    let index: Vec<Value> = serde_json::from_slice(&read("frames.json")).unwrap();
    let bytes = read("frames.bin");
    for chunk in [1, 7, 4096, bytes.len()] {
        let (mut buf, mut found) = (Vec::new(), Vec::new());
        for part in bytes.chunks(chunk) {
            buf.extend_from_slice(part);
            while let Some(body) = frame::split(&mut buf, MAX).unwrap() {
                found.push(body);
            }
        }
        assert!(buf.is_empty());
        assert_eq!(found.len(), index.len());
        for (body, entry) in found.iter().zip(&index) {
            let name = entry["name"].as_str().unwrap();
            let m = Message::from_slice(body).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(m.to_json(), entry["message"], "{name}");
        }
    }
}

/// What the kernel writes is what the file holds, byte for byte.
#[test]
fn the_kernels_frames_have_not_changed() {
    let index: Vec<Value> = serde_json::from_slice(&read("frames.json")).unwrap();
    let mut bytes = read("frames.bin");
    for entry in &index {
        let body = frame::split(&mut bytes, MAX).unwrap().unwrap();
        if entry["from"] == "kernel" {
            let again = Message::from_slice(&body).unwrap().to_bytes();
            assert_eq!(
                String::from_utf8_lossy(&again),
                String::from_utf8_lossy(&body),
                "{}",
                entry["name"]
            );
        }
    }
}

/// The error reply keeps its whole chain of causes, down to the module's own code.
#[test]
fn causes() {
    let index: Vec<Value> = serde_json::from_slice(&read("frames.json")).unwrap();
    let e = index.iter().find(|e| e["name"] == "error_reply").unwrap();
    let Message::Response {
        result: Err(error), ..
    } = Message::from_json(&e["message"]).unwrap()
    else {
        panic!("not an error");
    };
    let mut codes = Vec::new();
    let mut next = error.error_object();
    while let Some(o) = next {
        codes.push(o.code.to_string());
        next = o.cause.map(|c| *c);
    }
    assert_eq!(
        codes,
        [
            "host.service_failed",
            "host.module_error",
            "linalg.singular",
            "example.badsolver.pivot"
        ]
    );
}
