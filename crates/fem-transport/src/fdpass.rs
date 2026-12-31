//! Passing memory descriptors over a Unix socket (SCM_RIGHTS, D-081), and
//! the few OS calls around a child process. The only `unsafe` code of this
//! crate lives here; each block says why it is sound.

use std::io;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};

/// The descriptor number a module finds its control socket at. Also given
/// to the module as `FEM_SOCKET_FD`.
pub const MODULE_SOCKET_FD: RawFd = 3;

#[cfg(target_os = "linux")]
const SEND_FLAGS: libc::c_int = libc::MSG_NOSIGNAL;
#[cfg(not(target_os = "linux"))]
const SEND_FLAGS: libc::c_int = 0;

/// Sends `data` with one descriptor attached to its first byte. Returns how
/// many bytes went out (maybe fewer than `data.len()`; the caller sends the
/// rest as plain bytes). Non-blocking sockets give `WouldBlock`.
pub fn send_with_fd(sock: BorrowedFd<'_>, data: &[u8], fd: BorrowedFd<'_>) -> io::Result<usize> {
    let raw = fd.as_raw_fd();
    let mut iov = libc::iovec {
        iov_base: data.as_ptr() as *mut libc::c_void,
        iov_len: data.len(),
    };
    // A buffer big and aligned enough for one SCM_RIGHTS control message.
    let mut cbuf = [0u64; 8];
    // SAFETY: CMSG_SPACE only computes a size.
    let space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as u32) } as usize;
    assert!(space <= std::mem::size_of_val(&cbuf));
    // SAFETY: msghdr is a plain C struct; all-zero is a valid empty value.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = space as _;
    // SAFETY: msg_control points at `cbuf`, which holds `space` bytes, so
    // CMSG_FIRSTHDR returns a pointer inside it (not null, checked), and
    // CMSG_DATA points at room for one RawFd within the same buffer.
    unsafe {
        let c = libc::CMSG_FIRSTHDR(&msg);
        assert!(!c.is_null());
        (*c).cmsg_level = libc::SOL_SOCKET;
        (*c).cmsg_type = libc::SCM_RIGHTS;
        (*c).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<RawFd>() as u32) as _;
        std::ptr::write_unaligned(libc::CMSG_DATA(c) as *mut RawFd, raw);
    }
    // SAFETY: `msg` and everything it points to (iov over `data`, `cbuf`)
    // outlive the call; sendmsg only reads them.
    let n = unsafe { libc::sendmsg(sock.as_raw_fd(), &msg, SEND_FLAGS) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(n as usize)
}

/// Receives bytes and any descriptors sent with them (the module side of
/// [`send_with_fd`]; used by the test module and a future Rust SDK).
/// `Ok((0, _))` means the other side closed.
pub fn recv_with_fds(sock: BorrowedFd<'_>, buf: &mut [u8]) -> io::Result<(usize, Vec<OwnedFd>)> {
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr() as *mut libc::c_void,
        iov_len: buf.len(),
    };
    let mut cbuf = [0u64; 32];
    // SAFETY: msghdr is a plain C struct; all-zero is a valid empty value.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = std::mem::size_of_val(&cbuf) as _;
    #[cfg(target_os = "linux")]
    let flags = libc::MSG_CMSG_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = 0;
    // SAFETY: `msg` points at `buf` and `cbuf`, both alive and writable for
    // the call.
    let n = unsafe { libc::recvmsg(sock.as_raw_fd(), &mut msg, flags) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut fds = Vec::new();
    // SAFETY: the kernel filled `msg_control` with `msg_controllen` bytes of
    // control messages; CMSG_FIRSTHDR/NXTHDR walk them and stay inside.
    // Each SCM_RIGHTS payload holds whole RawFds that are now ours, so
    // wrapping each in an OwnedFd (closed on drop) is correct.
    unsafe {
        let mut c = libc::CMSG_FIRSTHDR(&msg);
        while !c.is_null() {
            if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                let data = libc::CMSG_DATA(c) as *const RawFd;
                let header = libc::CMSG_LEN(0) as usize;
                let count = ((*c).cmsg_len as usize - header) / std::mem::size_of::<RawFd>();
                for i in 0..count {
                    let fd = std::ptr::read_unaligned(data.add(i));
                    fds.push(OwnedFd::from_raw_fd(fd));
                }
            }
            c = libc::CMSG_NXTHDR(&msg, c);
        }
    }
    Ok((n as usize, fds))
}

/// Runs in the child between fork and exec: puts the control socket at
/// [`MODULE_SOCKET_FD`], keeps it open across exec, and (Linux) asks for
/// SIGKILL when the kernel dies, so a module never outlives it. Every
/// other descriptor closes on exec: libraries such as HDF5 open files
/// without that flag, and a module holding one would keep its lock.
///
/// Only async-signal-safe calls (dup2, fcntl, prctl, close_range).
pub(crate) fn child_setup(sock: RawFd) -> io::Result<()> {
    // SAFETY: plain syscalls on descriptor numbers; no memory is touched.
    unsafe {
        if sock != MODULE_SOCKET_FD {
            if libc::dup2(sock, MODULE_SOCKET_FD) < 0 {
                return Err(io::Error::last_os_error());
            }
        } else {
            let fl = libc::fcntl(sock, libc::F_GETFD);
            if fl < 0 || libc::fcntl(sock, libc::F_SETFD, fl & !libc::FD_CLOEXEC) < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        #[cfg(target_os = "linux")]
        {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) < 0 {
                return Err(io::Error::last_os_error());
            }
            // Fails on kernels before 5.11, which then keep what they had.
            libc::syscall(
                libc::SYS_close_range,
                (MODULE_SOCKET_FD + 1) as libc::c_uint,
                libc::c_uint::MAX,
                libc::CLOSE_RANGE_CLOEXEC,
            );
        }
        #[cfg(not(target_os = "linux"))]
        for fd in MODULE_SOCKET_FD + 1..256 {
            libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
    }
    Ok(())
}

/// Lets a command run `child_setup` before exec.
pub(crate) fn set_pre_exec(cmd: &mut tokio::process::Command, sock: RawFd) {
    // SAFETY: the closure only calls `child_setup`, which is
    // async-signal-safe and touches no memory shared with the parent.
    unsafe {
        cmd.pre_exec(move || child_setup(sock));
    }
}

/// Sends SIGKILL to every process of a group.
pub(crate) fn kill_group(id: i32) {
    // SAFETY: plain system call on a number. A group that is gone is ESRCH.
    unsafe { libc::kill(-id, libc::SIGKILL) };
}

/// Wraps descriptor 3 as the module's control socket (module side).
///
/// # Safety
///
/// Descriptor [`MODULE_SOCKET_FD`] must be open, be a Unix stream socket
/// and not be owned by anything else in this process.
pub unsafe fn module_socket() -> std::os::unix::net::UnixStream {
    // SAFETY: guaranteed by the caller.
    unsafe { std::os::unix::net::UnixStream::from_raw_fd(MODULE_SOCKET_FD) }
}
