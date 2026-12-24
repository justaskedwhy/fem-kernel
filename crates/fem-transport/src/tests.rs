use fem_ids::codes;
use serde_json::json;

use crate::frame::{self, MAX_FRAME};
use crate::*;

#[test]
fn frames_round_trip_and_split() {
    let a = frame::encode(b"{\"a\":1}", MAX_FRAME).unwrap();
    let b = frame::encode(b"[]", MAX_FRAME).unwrap();
    let mut buf = [a.clone(), b].concat();
    assert_eq!(
        frame::split(&mut buf, MAX_FRAME).unwrap().unwrap(),
        b"{\"a\":1}"
    );
    assert_eq!(frame::split(&mut buf, MAX_FRAME).unwrap().unwrap(), b"[]");
    assert!(frame::split(&mut buf, MAX_FRAME).unwrap().is_none());
    let mut half = a[..5].to_vec();
    assert!(frame::split(&mut half, MAX_FRAME).unwrap().is_none());
}

#[test]
fn oversized_frames_are_refused_before_allocation() {
    let e = frame::encode(&[b' '; 33], 32).unwrap_err();
    assert_eq!(e.code(), codes::TRANSPORT_FRAME_TOO_LARGE);
    let mut buf = u32::MAX.to_le_bytes().to_vec();
    let e = frame::split(&mut buf, MAX_FRAME).unwrap_err();
    assert_eq!(e.code(), codes::TRANSPORT_FRAME_TOO_LARGE);
}

#[test]
fn messages_round_trip() {
    let msgs = [
        Message::request(7, "run", json!({"operation": "local"})),
        Message::Request {
            id: Id::Str("m1".into()),
            method: "core.alloc".into(),
            params: json!({"bytes": 64}),
        },
        Message::Response {
            id: Id::Num(7),
            result: Ok(json!({"outputs": {}})),
        },
        Message::Response {
            id: Id::Num(8),
            result: Err(RpcError::new(codes::TRANSPORT_CLOSED, "gone")),
        },
        Message::notification("$/cancel", json!({"id": 7})),
    ];
    for m in msgs {
        let back = Message::from_slice(&m.to_bytes()).unwrap();
        assert_eq!(back, m);
    }
    let e = RpcError::new(codes::STORE_HISTORY_FULL, "full");
    assert_eq!(e.code, -32003, "invalid_input");
    assert_eq!(e.error_code().as_deref(), Some("store.history_full"));
    assert!(e.error_object().is_some());
}

#[test]
fn bad_messages_are_named() {
    for bad in [
        &b"not json"[..],
        b"[1,2]",
        b"{\"id\":1,\"method\":\"x\"}",
        b"{\"jsonrpc\":\"2.0\",\"id\":1}",
        b"{\"jsonrpc\":\"2.0\",\"id\":-1,\"method\":\"x\"}",
        b"{\"jsonrpc\":\"2.0\",\"method\":\"x\",\"params\":[1]}",
        b"{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":1,\"error\":{}}",
    ] {
        let e = Message::from_slice(bad).unwrap_err();
        assert_eq!(e.code(), codes::TRANSPORT_BAD_MESSAGE, "{e}");
    }
    let m = Message::from_slice(br#"{"jsonrpc":"2.0","method":"log","extra":1}"#).unwrap();
    assert!(
        matches!(m, Message::Notification { .. }),
        "unknown fields ignored"
    );
}

#[test]
fn t0_placeholders() {
    let call = T0Call {
        module: fem_ids::ModuleId::new("test.echo"),
        command: vec![],
        dir: "/run/c1".into(),
        params: json!({}),
        inputs: vec![],
        outputs: vec!["mesh".into()],
        optional: vec![],
        env: vec![],
    };
    assert_eq!(t0::fill("{output.mesh}", &call), "/run/c1/out/mesh.h5");
    assert_eq!(t0::fill("--in={input}", &call), "--in=/run/c1/in");
    assert_eq!(t0::fill("{request}", &call), "/run/c1/request.json");
}
