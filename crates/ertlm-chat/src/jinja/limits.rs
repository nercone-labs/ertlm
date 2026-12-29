//! Resource accounting for the custom JSON filter and the final render.
//! MiniJinja charges a filter's result, but the filter must bound the
//! temporary values it creates before returning.
use super::{ChatError, ErrorKind, JinjaError, JinjaValue, Map, Value};
use minijinja::State;
use minijinja::value::ValueKind;
use std::{fmt, io};

pub(super) const FUEL: u64 = 1 << 21;
pub(super) const OUTPUT: usize = 64 << 20;
pub(super) const SOURCE: usize = 256 << 10;
pub(super) const SEGMENTS: usize = 1 << 20;
pub(super) const DEPTH: usize = 128;

/// The stack a template is compiled and rendered on.
///
/// MiniJinja walks nested values and nested expressions by recursion and
/// bounds neither depth: only the fuel bounds what a template can nest (a
/// level costs 1.5 at least) and the source what it can write nested (a
/// byte a level). A level takes at most 300 bytes of stack for each fuel
/// it cost, or 440 for each byte of source, so this holds both. It is
/// address space: only what is touched takes memory.
pub(super) const STACK: usize = 768 << 20;

/// Run `work` on a thread with [`STACK`]. What it makes of nested values
/// must be gone when it returns: dropping them needs the stack too.
pub(super) fn on_deep_stack<T: Send>(work: impl FnOnce() -> T + Send) -> Result<T, ChatError> {
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new()
            .name("chat-template".into())
            .stack_size(STACK)
            .spawn_scoped(scope, work)
            .map_err(|e| ChatError::OutOfMemory(format!("no memory to run the chat template in: {e}")))?;
        thread.join().map_err(|panic| std::panic::resume_unwind(panic))
    })
}

pub(super) struct Buffer {
    bytes: Vec<u8>,
    limit: usize,
}

impl Buffer {
    pub(super) fn new(limit: usize) -> Self {
        Self { bytes: Vec::new(), limit }
    }

    pub(super) fn finish(self) -> Result<String, JinjaError> {
        String::from_utf8(self.bytes).map_err(|_| invalid("template emitted invalid UTF-8"))
    }

    fn append(&mut self, text: &[u8]) -> Result<(), ()> {
        if text.len() > self.limit - self.bytes.len() {
            return Err(());
        }
        self.bytes.try_reserve(text.len()).map_err(|_| ())?;
        self.bytes.extend_from_slice(text);
        Ok(())
    }
}

impl fmt::Write for Buffer {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.append(text.as_bytes()).map_err(|()| fmt::Error)
    }
}

impl io::Write for Buffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.append(bytes).map_err(|()| io::Error::other("chat template exceeds its output budget"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) fn invalid(detail: impl Into<String>) -> JinjaError {
    JinjaError::new(ErrorKind::InvalidOperation, detail.into())
}

/// Charge a temporary copy before allocating it. Bytes may also become
/// numeric JSON entries, which cost at least one slot per byte.
fn charge(state: &State<'_, '_>, value: &JinjaValue) -> Result<(), JinjaError> {
    let bytes = value.as_bytes().map_or(0, <[u8]>::len);
    let cost = if value.kind() == ValueKind::Bytes { bytes } else { bytes.div_ceil(64) };
    state.consume_fuel(1 + cost as u64)
}

/// Iterate lazily. An iterable's reported length is never used as a
/// capacity, and nested collections cannot run past the depth bound.
pub(super) fn json(state: &State<'_, '_>, value: &JinjaValue, depth: usize) -> Result<Value, JinjaError> {
    if depth > DEPTH {
        return Err(invalid("tojson nesting exceeds the limit"));
    }
    charge(state, value)?;
    match value.kind() {
        ValueKind::Seq | ValueKind::Iterable => {
            let mut items = Vec::new();
            for item in value.try_iter()? {
                let item = json(state, &item, depth + 1)?;
                items.try_reserve(1).map_err(|_| invalid("cannot allocate tojson array"))?;
                items.push(item);
            }
            Ok(Value::Array(items))
        }
        ValueKind::Map => {
            let mut out = Map::new();
            let pairs = value
                .as_object()
                .and_then(|v| v.try_iter_pairs())
                .ok_or_else(|| invalid("cannot iterate tojson map"))?;
            for (key, x) in pairs {
                charge(state, &key)?;
                let name = match key.kind() {
                    ValueKind::String => key.as_str().ok_or_else(|| invalid("invalid tojson key"))?.to_string(),
                    ValueKind::Bool | ValueKind::Number => {
                        // Follow serde_json's conversion of non-string keys.
                        let one = std::collections::BTreeMap::from([(key, ())]);
                        let obj = serde_json::to_value(one).map_err(|e| invalid(e.to_string()))?;
                        obj.as_object()
                            .and_then(|m| m.keys().next())
                            .cloned()
                            .ok_or_else(|| invalid("invalid tojson key"))?
                    }
                    _ => return Err(invalid("tojson object keys must be strings or numbers")),
                };
                out.insert(name, json(state, &x, depth + 1)?);
            }
            Ok(Value::Object(out))
        }
        ValueKind::Invalid => Err(invalid("invalid value in tojson")),
        _ => serde_json::to_value(value).map_err(|e| invalid(e.to_string())),
    }
}

/// Read only the two separators and check that there is no third one.
pub(super) fn separators(
    state: &State<'_, '_>,
    value: Option<JinjaValue>,
) -> Result<Option<(String, String)>, JinjaError> {
    let Some(v) = value else { return Ok(None) };
    let mut it = v.try_iter()?;
    let bad = || invalid("tojson separators must be two strings");
    let mut one = || {
        let item = it.next().ok_or_else(bad)?;
        charge(state, &item)?;
        Ok::<_, JinjaError>(item.as_str().ok_or_else(bad)?.to_owned())
    };
    let pair = (one()?, one()?);
    if it.next().is_some() {
        return Err(bad());
    }
    Ok(Some(pair))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn output_limit_is_in_bytes_and_a_failed_write_is_atomic() {
        let mut b = Buffer::new(5);
        fmt::Write::write_str(&mut b, "猫").unwrap();
        assert!(io::Write::write_all(&mut b, b"abc").is_err());
        io::Write::write_all(&mut b, b"ab").unwrap();
        assert!(fmt::Write::write_str(&mut b, "!").is_err());
        assert_eq!(b.finish().unwrap(), "猫ab");
    }
}
