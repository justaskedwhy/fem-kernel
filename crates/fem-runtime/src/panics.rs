//! Bugs of the kernel (panics) that are caught: what the error says of them.

use std::any::Any;
use std::cell::RefCell;

thread_local! {
    /// Where the last panic of this thread was.
    static PLACE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// From now on a panic is not printed, but remembered for [`panic_text`] and
/// written to the log. For a program that catches them and says so itself.
pub fn quiet_panics() {
    std::panic::set_hook(Box::new(|p| {
        let place = p.location().map(|l| format!("{}:{}", l.file(), l.line()));
        let trace = std::backtrace::Backtrace::force_capture();
        let text = text_of(p.payload());
        let at = place.clone().unwrap_or_default();
        tracing::error!(target: "exec", at, "a bug in fem: {text}\n{trace}");
        PLACE.with(|x| *x.borrow_mut() = place);
    }));
}

fn text_of(payload: &(dyn Any + Send)) -> String {
    let text = payload.downcast_ref::<&str>().map(|s| s.to_string());
    let text = text.or_else(|| payload.downcast_ref::<String>().cloned());
    text.unwrap_or_else(|| "unknown panic".into())
}

/// The message of a panic that this thread caught, with its place in the
/// source where [`quiet_panics`] noted it.
pub fn panic_text(payload: &(dyn Any + Send)) -> String {
    let text = text_of(payload);
    match PLACE.with(|x| x.borrow_mut().take()) {
        Some(at) => format!("{text} ({at})"),
        None => text,
    }
}
