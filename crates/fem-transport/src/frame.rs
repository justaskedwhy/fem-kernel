//! Frames: a u32 little-endian length, then that many bytes of UTF-8 JSON
//! (D-081). At most [`MAX_FRAME`] bytes; arrays never travel inside a frame.

use crate::{Result, TransportError};

/// The frame size limit: 16 MiB.
pub const MAX_FRAME: usize = 16 << 20;

/// Builds a frame (length prefix + body).
pub fn encode(body: &[u8], max: usize) -> Result<Vec<u8>> {
    if body.len() > max {
        return Err(TransportError::FrameTooLarge {
            len: body.len(),
            max,
        });
    }
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    Ok(out)
}

/// Takes one whole frame body off the front of `buf`, if one is there.
/// Fails at once on a length over `max`, before anything is allocated.
pub fn split(buf: &mut Vec<u8>, max: usize) -> Result<Option<Vec<u8>>> {
    if buf.len() < 4 {
        return Ok(None);
    }
    let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if len > max {
        return Err(TransportError::FrameTooLarge { len, max });
    }
    if buf.len() < 4 + len {
        return Ok(None);
    }
    let body = buf[4..4 + len].to_vec();
    buf.drain(..4 + len);
    Ok(Some(body))
}
