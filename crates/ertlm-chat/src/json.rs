use std::borrow::Cow;
use std::fmt;

use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

/// Follows the structure of JSON text byte by byte, wherever its pieces are
/// cut: how deep it is in arrays and objects, and whether in a string.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JSONScanner {
    pub depth: usize,
    pub quoted: bool,
    escaped: bool,
}

impl JSONScanner {
    pub fn read(&mut self, byte: u8) {
        if self.escaped {
            self.escaped = false;
        } else if self.quoted {
            match byte {
                b'\\' => self.escaped = true,
                b'"' => self.quoted = false,
                _ => {}
            }
        } else {
            match byte {
                b'"' => self.quoted = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' => self.depth = self.depth.saturating_sub(1),
                _ => {}
            }
        }
    }
}

/// A value of JSON in which no object has a key twice.
struct Unique(Value);

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Unique, D::Error> {
        struct Reader;

        impl<'de> Visitor<'de> for Reader {
            type Value = Value;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON value without repeated keys")
            }

            fn visit_unit<E: Error>(self) -> Result<Value, E> {
                Ok(Value::Null)
            }

            fn visit_bool<E: Error>(self, value: bool) -> Result<Value, E> {
                Ok(value.into())
            }

            fn visit_i64<E: Error>(self, value: i64) -> Result<Value, E> {
                Ok(value.into())
            }

            fn visit_u64<E: Error>(self, value: u64) -> Result<Value, E> {
                Ok(value.into())
            }

            fn visit_f64<E: Error>(self, value: f64) -> Result<Value, E> {
                Ok(value.into())
            }

            fn visit_str<E: Error>(self, value: &str) -> Result<Value, E> {
                Ok(value.into())
            }

            fn visit_string<E: Error>(self, value: String) -> Result<Value, E> {
                Ok(value.into())
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Value, A::Error> {
                let mut array: Vec<Value> = Vec::new();
                while let Some(Unique(value)) = items.next_element()? {
                    array.push(value);
                }
                Ok(array.into())
            }

            fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Value, A::Error> {
                let mut object: Map<String, Value> = Map::new();
                while let Some((key, Unique(value))) = entries.next_entry::<String, Unique>()? {
                    if object.contains_key(&key) {
                        return Err(A::Error::custom("a repeated key"));
                    }
                    object.insert(key, value);
                }
                Ok(object.into())
            }
        }

        deserializer.deserialize_any(Reader).map(Unique)
    }
}

/// JSON read without changing the numbers in it, or choosing among values of one key.
///
/// A number becomes an integer of 64 bits or a float of 64 bits. One that is
/// neither (an id of 23 digits) would silently become another number: it is
/// read as a string of its digits instead.
pub struct ExactJSON;

impl ExactJSON {
    /// The value written in `text`; `None` if it is not JSON, or gives an object a key twice:
    /// which value was meant is not known.
    pub fn read(text: &str) -> Option<Value> {
        serde_json::from_str(&ExactJSON::quoted(text)).ok().map(|Unique(value)| value)
    }

    /// `text` with each number that a [`Value`] would change in quotes.
    fn quoted(text: &str) -> Cow<'_, str> {
        let numeric = |b: &u8| matches!(b, b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E');
        let bytes: &[u8] = text.as_bytes();
        let mut out: String = String::new();
        // The bytes of `text` that are in `out`.
        let mut copied: usize = 0;
        let mut scanner: JSONScanner = JSONScanner::default();
        let mut at: usize = 0;
        while let Some(&byte) = bytes.get(at) {
            scanner.read(byte);
            if scanner.quoted || !matches!(byte, b'0'..=b'9' | b'-') {
                at += 1;
                continue;
            }
            let end: usize = at + bytes[at..].iter().take_while(|b| numeric(b)).count();
            let number: &str = &text[at..end];
            // (A key is no number, and in quotes it would be one.)
            let is_key = || bytes[end..].iter().find(|b| !b.is_ascii_whitespace()) == Some(&b':');
            if ExactJSON::keeps(number) == Some(false) && !is_key() {
                out.push_str(&text[copied..at]);
                out.push('"');
                out.push_str(number);
                out.push('"');
                copied = end;
            }
            at = end;
        }
        if copied == 0 {
            return Cow::Borrowed(text);
        }
        out.push_str(&text[copied..]);
        Cow::Owned(out)
    }

    /// Whether a [`Value`] holds the `number` that is written: an integer of
    /// 64 bits, or the number a float is read and written as (`1.10`, which
    /// is 1.1, but not 0.1 with twenty more digits). `None` if it is not a
    /// number in JSON.
    pub fn keeps(number: &str) -> Option<bool> {
        let read: Number = serde_json::from_str(number).ok()?;
        if !read.is_f64() {
            return Some(true);
        }
        // (An integer read as a float is one of more than 64 bits, whose
        // last digits a float drops when it is written. `-0` is the other.)
        let integer: bool = !number.contains(['.', 'e', 'E']) && number != "-0";
        let written: String = format!("{:e}", read.as_f64()?);
        Some(!integer && ExactJSON::decimal(number) == ExactJSON::decimal(&written))
    }

    /// The digits of a decimal number, from its first to its last that is not
    /// 0, and the power of ten of the last; without its sign. `None` for an
    /// exponent that no float has.
    fn decimal(number: &str) -> Option<(String, i64)> {
        let (mantissa, exponent) = number.split_once(['e', 'E']).unwrap_or((number, "0"));
        let mantissa: &str = mantissa.trim_start_matches('-');
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let digits: String = format!("{whole}{fraction}");
        let kept: &str = digits.trim_end_matches('0');
        if kept.is_empty() {
            return Some((String::new(), 0));
        }
        let shift: i64 = (digits.len() - kept.len()) as i64 - fraction.len() as i64;
        let exponent: i64 = exponent.parse::<i64>().ok()?.checked_add(shift)?;
        Some((kept.trim_start_matches('0').to_string(), exponent))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn numbers_are_kept_or_quoted() {
        for (number, keeps) in [
            ("0", true),
            ("-0", true),
            ("-5", true),
            ("18446744073709551615", true),
            ("18446744073709551616", false),
            ("-9223372036854775808", true),
            ("-9223372036854775809", false),
            ("12345678901234567890123", false),
            ("1.10", true),
            ("100.0e-2", true),
            ("-0.0", true),
            ("0.1", true),
            ("0.10000000000000000000000000001", false),
            ("0.30000000000000004", true),
            ("1234567e10", true),
            ("1e22", true),
            ("5e-324", true),
            ("1e-400", false),
            ("1e-99999999999999999999", false),
            ("0e99999999999999999999", true),
        ] {
            assert_eq!(ExactJSON::keeps(number), Some(keeps), "{number}");
        }
        for not_a_number in ["", "-", "01", "1.", ".5", "+1", "1e", "1.2.3", "1e400", "--1", "NaN"] {
            assert_eq!(ExactJSON::keeps(not_a_number), None, "{not_a_number}");
        }
    }

    #[test]
    fn a_value_is_read_with_all_its_digits() {
        let read = |text: &str| ExactJSON::read(text);
        assert_eq!(
            read(
                r#"{"id": 12345678901234567890123, "9999999999999999999999": [1.10, -7, "\"99999999999999999999999"]}"#
            ),
            Some(
                json!({"id": "12345678901234567890123", "9999999999999999999999": [1.1, -7, "\"99999999999999999999999"]})
            )
        );
        assert_eq!(read("[1.2.3]"), None);
        assert_eq!(read("[012345678901234567890123]"), None);
        assert_eq!(read("[1e400]"), None);
        assert_eq!(read("{99999999999999999999999: 1}"), None);
        for twice in [r#"{"a": 1, "a": 1}"#, r#"[{"b": {"a": 1, "c": 2, "a": 3}}]"#, r#"{"a": 1, "\u0061": 2}"#] {
            assert_eq!(read(twice), None, "{twice}");
        }
        assert_eq!(
            read(r#"{"a": {"a": null}, "b": [true, {"a": ""}]}"#),
            Some(json!({"a": {"a": null}, "b": [true, {"a": ""}]}))
        );
        assert_eq!(read("京"), None);
    }

    #[test]
    fn a_scanner_knows_strings_and_depth() {
        let mut scanner: JSONScanner = JSONScanner::default();
        let states: Vec<(usize, bool)> = br#"{"a\"}":[1]}"#
            .iter()
            .map(|b| {
                scanner.read(*b);
                (scanner.depth, scanner.quoted)
            })
            .collect();
        let (outside, inside) = ((1, false), (1, true));
        assert_eq!(states[..8], [outside, inside, inside, inside, inside, inside, outside, outside]);
        assert_eq!(states[8..], [(2, false), (2, false), outside, (0, false)]);
    }
}
