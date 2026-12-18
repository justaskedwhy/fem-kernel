//! Frames: a u32 little-endian length, then that many bytes of UTF-8 JSON
//! (D-081). At most [`MAX_FRAME`] bytes; arrays never travel inside a frame.

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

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

/// Reads one frame body. `Ok(None)` at a clean end of stream (the other
/// side closed between frames); `Err(Closed)` style handling of a stream
/// that ends inside a frame is left to the caller, which gets an
/// `UnexpectedEof` as `Ok(None)` too.
pub async fn read<R: AsyncRead + Unpin>(r: &mut R, max: usize) -> Result<Option<Vec<u8>>> {
    let mut len = [0u8; 4];
    if r.read_exact(&mut len).await.is_err() {
        return Ok(None);
    }
    let len = u32::from_le_bytes(len) as usize;
    if len > max {
        return Err(TransportError::FrameTooLarge { len, max });
    }
    let mut body = vec![0u8; len];
    if r.read_exact(&mut body).await.is_err() {
        return Ok(None);
    }
    Ok(Some(body))
}

/// Writes one frame. `Ok(false)` if the other side is gone.
pub async fn write<W: AsyncWrite + Unpin>(w: &mut W, frame: &[u8]) -> bool {
    w.write_all(frame).await.is_ok() && w.flush().await.is_ok()
}
