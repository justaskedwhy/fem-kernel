//! A tiny T1 module for fem-transport's tests. It speaks the protocol the
//! way an SDK will: frames on descriptor 3, descriptors received with
//! `$/segment_open`, logs on stderr.
//!
//! Methods: `initialize`, `echo` (returns params), `sum` (adds up the f64s
//! of a shared segment), `ask` (calls the kernel's `core.test.double` and
//! returns its answer), `spam` (prints a lot to stdout and stderr), `crash`
//! (exits with code 3), `odd_output`, `start_other`, `deaf`, `hang` (never answers), `fd_count`, `shutdown`.

#![allow(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;

use fem_transport::frame::{self, MAX_FRAME};
use fem_transport::{Id, Message, RpcError, fdpass};
use serde_json::{Value, json};

struct Conn {
    sock: UnixStream,
    buf: Vec<u8>,
    fds: VecDeque<OwnedFd>,
}

impl Conn {
    fn recv(&mut self) -> Option<Message> {
        loop {
            if let Some(body) = frame::split(&mut self.buf, MAX_FRAME).expect("frame") {
                return Some(Message::from_slice(&body).expect("message"));
            }
            let mut tmp = vec![0u8; 64 * 1024];
            let (n, fds) = fdpass::recv_with_fds(self.sock.as_fd(), &mut tmp).expect("recvmsg");
            if n == 0 {
                return None;
            }
            self.fds.extend(fds);
            self.buf.extend_from_slice(&tmp[..n]);
        }
    }

    fn send(&mut self, m: &Message) {
        let f = frame::encode(&m.to_bytes(), MAX_FRAME).expect("encode");
        self.sock.write_all(&f).expect("write");
    }
}

fn fd_count() -> usize {
    std::fs::read_dir("/dev/fd").map(|d| d.count()).unwrap_or(0)
}

fn main() {
    // SAFETY: the kernel starts this program with its socket at fd 3.
    let sock = unsafe { fdpass::module_socket() };
    let mut c = Conn {
        sock,
        buf: Vec::new(),
        fds: VecDeque::new(),
    };
    let mut segments: HashMap<String, (std::fs::File, usize)> = HashMap::new();
    let mut next_id = 1000u64;
    eprintln!("echo module up");
    while let Some(msg) = c.recv() {
        match msg {
            Message::Notification { method, params } => match method.as_str() {
                "$/segment_open" => {
                    let name = params["name"].as_str().unwrap().to_string();
                    let len = params["len"].as_u64().unwrap() as usize;
                    let fd = c.fds.pop_front().expect("descriptor with $/segment_open");
                    segments.insert(name, (std::fs::File::from(fd), len));
                }
                "$/segment_closed" => {
                    segments.remove(params["name"].as_str().unwrap());
                }
                _ => {}
            },
            Message::Response { .. } => {}
            Message::Request { id, method, params } => {
                let result: Result<Value, RpcError> = match method.as_str() {
                    "initialize" => Ok(json!({
                        "module": "test.echo", "version": "0.1.0",
                        "kernel_api": params["kernel_api"], "transport": "shm"
                    })),
                    "echo" => Ok(params),
                    "sum" => {
                        let (f, len) = &segments[params["name"].as_str().unwrap()];
                        // Map it, as an SDK does: macOS shared-memory objects
                        // cannot be read with pread, only mapped.
                        let p = unsafe {
                            libc::mmap(
                                std::ptr::null_mut(),
                                *len,
                                libc::PROT_READ,
                                libc::MAP_SHARED,
                                f.as_raw_fd(),
                                0,
                            )
                        };
                        assert!(p != libc::MAP_FAILED, "mmap failed");
                        let bytes =
                            unsafe { std::slice::from_raw_parts(p as *const u8, *len) }.to_vec();
                        unsafe { libc::munmap(p, *len) };
                        let s: f64 = bytes
                            .chunks_exact(8)
                            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
                            .sum();
                        Ok(json!({"sum": s}))
                    }
                    "ask" => {
                        next_id += 1;
                        c.send(&Message::Notification {
                            method: "log".into(),
                            params: json!({"message": "asking the kernel"}),
                        });
                        c.send(&Message::Request {
                            id: Id::Str(format!("m{next_id}")),
                            method: "core.test.double".into(),
                            params: json!({"x": params["x"]}),
                        });
                        let mut answer = None;
                        while answer.is_none() {
                            match c.recv() {
                                Some(Message::Response { result, .. }) => answer = Some(result),
                                Some(_) => {}
                                None => return,
                            }
                        }
                        answer.unwrap()
                    }
                    "spam" => {
                        let mut out = std::io::stdout().lock();
                        for i in 0..20_000 {
                            writeln!(out, "{{\"not\": \"a frame\", \"line\": {i}}}").unwrap();
                            if i % 1000 == 0 {
                                eprintln!("spam {i}");
                            }
                        }
                        out.flush().unwrap();
                        Ok(json!({"done": true}))
                    }
                    // One line that is not UTF-8, one without an end for long.
                    "odd_output" => {
                        let mut err = std::io::stderr().lock();
                        err.write_all(b"L\xe4nge = 3\n").unwrap();
                        err.write_all(&vec![b'.'; 1 << 20]).unwrap();
                        err.write_all(b"\nafter\n").unwrap();
                        Ok(json!({}))
                    }
                    // A program that outlives the call and the module.
                    "start_other" => {
                        let c = std::process::Command::new("sleep").arg("300").spawn();
                        #[allow(clippy::zombie_processes)]
                        let pid = c.unwrap().id();
                        Ok(json!({"pid": pid}))
                    }
                    // Answers, and then reads nothing for a while.
                    "deaf" => {
                        let ms = params["ms"].as_u64().unwrap();
                        c.send(&Message::Response {
                            id,
                            result: Ok(json!({})),
                        });
                        std::thread::sleep(std::time::Duration::from_millis(ms));
                        continue;
                    }
                    "crash" => {
                        eprintln!("about to crash");
                        std::process::exit(3);
                    }
                    "hang" => loop {
                        std::thread::sleep(std::time::Duration::from_secs(60));
                    },
                    "fd_count" => Ok(json!({"fds": fd_count(), "segments": segments.len()})),
                    "shutdown" => {
                        c.send(&Message::Response {
                            id,
                            result: Ok(json!({})),
                        });
                        return;
                    }
                    other => Err(RpcError::method_not_found(other)),
                };
                c.send(&Message::Response { id, result });
            }
        }
    }
}
