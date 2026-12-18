#![no_main]
//! Feeds arbitrary bytes to the frame splitter and the message parser:
//! neither may panic, and a parsed message must survive a round trip.

use fem_transport::Message;
use fem_transport::frame;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut buf = data.to_vec();
    while let Ok(Some(body)) = frame::split(&mut buf, 1 << 20) {
        if let Ok(m) = Message::from_slice(&body) {
            assert_eq!(Message::from_slice(&m.to_bytes()).unwrap(), m);
        }
    }
    if let Ok(m) = Message::from_slice(data) {
        assert_eq!(Message::from_slice(&m.to_bytes()).unwrap(), m);
    }
});
