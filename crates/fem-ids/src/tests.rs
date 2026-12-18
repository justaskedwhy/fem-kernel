use super::*;

#[test]
fn numeric_ids_are_plain_numbers_on_the_wire() {
    assert_eq!(serde_json::to_string(&ObjectId(42)).unwrap(), "42");
    assert_eq!(
        serde_json::from_str::<ObjectId>("42").unwrap(),
        ObjectId(42)
    );
    assert_eq!(serde_json::to_string(&TaskId(7)).unwrap(), "7");
    assert_eq!(serde_json::from_str::<TaskId>("7").unwrap(), TaskId(7));
    for raw in [1u64, 2, MAX_WIRE_ID] {
        for json in [
            serde_json::to_string(&SegmentId(raw)).unwrap(),
            serde_json::to_string(&LeaseId(raw)).unwrap(),
            serde_json::to_string(&CallId(raw)).unwrap(),
            serde_json::to_string(&RunId(raw)).unwrap(),
            serde_json::to_string(&HistoryId(raw)).unwrap(),
        ] {
            assert_eq!(json, raw.to_string());
        }
    }
}

#[test]
fn name_ids_are_plain_strings_on_the_wire() {
    let m = ModuleId::new("fem.ref.bdf");
    assert_eq!(serde_json::to_string(&m).unwrap(), "\"fem.ref.bdf\"");
    assert_eq!(
        serde_json::from_str::<ModuleId>("\"fem.ref.bdf\"").unwrap(),
        m
    );
    let s = ServiceName::from("core.history.append");
    assert_eq!(
        serde_json::from_str::<ServiceName>(&serde_json::to_string(&s).unwrap()).unwrap(),
        s
    );
    let st = StageId::from("assemble");
    assert_eq!(st.to_string(), "assemble");
}

#[test]
fn hash256_is_64_hex_characters() {
    let mut bytes = [0u8; 32];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = (i * 9) as u8;
    }
    let h = Hash256(bytes);
    let hex = h.to_hex();
    assert_eq!(hex.len(), 64);
    assert_eq!(Hash256::from_hex(&hex), Some(h));
    assert_eq!(Hash256::from_hex(&hex.to_uppercase()), Some(h));
    let json = serde_json::to_string(&h).unwrap();
    assert_eq!(json, format!("\"{hex}\""));
    assert_eq!(serde_json::from_str::<Hash256>(&json).unwrap(), h);
    assert!(Hash256::from_hex("abc").is_none());
    assert!(Hash256::from_hex(&"g".repeat(64)).is_none());
    assert!(serde_json::from_str::<Hash256>("\"zz\"").is_err());
}

#[test]
fn idgen_starts_at_one_and_never_issues_zero() {
    let g: IdGen<ObjectId> = IdGen::new();
    assert_eq!(g.next(), ObjectId(1));
    assert_eq!(g.next(), ObjectId(2));
    assert_eq!(g.issued(), 2);
}

#[test]
fn idgen_from_several_threads_issues_unique_ids() {
    use std::collections::HashSet;
    let g = std::sync::Arc::new(IdGen::<CallId>::new());
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let g = g.clone();
            std::thread::spawn(move || (0..1000).map(|_| g.next()).collect::<Vec<_>>())
        })
        .collect();
    let mut all = HashSet::new();
    for h in handles {
        for id in h.join().unwrap() {
            assert!(all.insert(id), "duplicate id {id}");
        }
    }
    assert_eq!(all.len(), 8000);
    assert!(!all.contains(&CallId(0)));
}

#[test]
fn numeric_id_max_stays_below_2_pow_53() {
    assert_eq!(<TaskId as NumericId>::MAX, u32::MAX as u64);
    assert_eq!(<ObjectId as NumericId>::MAX, MAX_WIRE_ID);
}

#[test]
fn categories_have_fixed_jsonrpc_numbers() {
    assert_eq!(Category::InvalidParams.jsonrpc_code(), -32001);
    assert_eq!(Category::Internal.jsonrpc_code(), -32603);
    for c in Category::ALL {
        assert_eq!(Category::from_jsonrpc_code(c.jsonrpc_code()), Some(c));
        assert_eq!(Category::from_name(c.as_str()), Some(c));
        assert_eq!(
            serde_json::to_string(&c).unwrap(),
            format!("\"{}\"", c.as_str())
        );
    }
    assert_eq!(Category::from_jsonrpc_code(-1), None);
}

#[test]
fn catalog_is_sorted_unique_and_well_formed() {
    for list in [ERRORS, WARNINGS] {
        for pair in list.windows(2) {
            assert!(
                pair[0].code < pair[1].code,
                "not sorted: {} {}",
                pair[0].code,
                pair[1].code
            );
        }
        for e in list {
            assert!(e.code.0.contains('.'));
            assert!(!e.meaning.is_empty(), "{} has no meaning", e.code);
            assert!(e.from.starts_with("D-"), "{} has no decision", e.code);
        }
    }
    for w in WARNINGS {
        assert!(w.category.is_none());
    }
}

#[test]
fn catalog_lookups() {
    assert_eq!(category_of("units.syntax"), Some(Category::InvalidParams));
    assert_eq!(
        codes::UNITS_SYNTAX.category(),
        Some(Category::InvalidParams)
    );
    assert_eq!(codes::SHM_OOM.category(), Some(Category::Internal));
    assert_eq!(
        codes::RUNTIME_CANCELLED.category(),
        Some(Category::TimeoutCancelled)
    );
    // The two wrappers take their category from the error they carry.
    assert_eq!(category_of("host.service_failed"), None);
    assert_eq!(category_of("host.module_error"), None);
    assert_eq!(category_of("mylab.dg.bad_penalty"), None);
    // Every error except the wrappers has a category.
    let without: Vec<_> = ERRORS
        .iter()
        .filter(|e| e.category.is_none())
        .map(|e| e.code.0)
        .collect();
    assert_eq!(without, ["host.module_error", "host.service_failed"]);
    assert_eq!(warnings::HOST_LEASE_LEAK.as_str(), "host.lease_leak");
}

#[test]
fn error_code_serializes_as_string() {
    assert_eq!(
        serde_json::to_string(&codes::UNITS_SYNTAX).unwrap(),
        "\"units.syntax\""
    );
    assert_eq!(codes::UNITS_SYNTAX.to_string(), "units.syntax");
}
