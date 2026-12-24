use serde_json::{Map, Value};

use ertlm::SamplerConfig;

use crate::errors::APIError;

/// Typed reading of a JSON request object: a field that is present but of the
/// wrong type is an error, never silently ignored.
pub struct Params<'a> {
    object: &'a Map<String, Value>,
}

impl<'a> Params<'a> {
    /// An upper bound of the JSON values `body` holds (numbers, strings,
    /// arrays, objects, ...): the document, and one after each `[`, `{`, `,`
    /// and `:` outside strings. Found in one pass, without reading the JSON.
    pub fn values(body: &[u8]) -> usize {
        let (mut count, mut quoted, mut escaped): (usize, bool, bool) = (1, false, false);
        for byte in body {
            if quoted {
                match byte {
                    _ if escaped => escaped = false,
                    b'\\' => escaped = true,
                    b'"' => quoted = false,
                    _ => {}
                }
            } else {
                match byte {
                    b'"' => quoted = true,
                    b'[' | b'{' | b',' | b':' => count += 1,
                    _ => {}
                }
            }
        }
        count
    }

    /// The body as a JSON object of at most `max_values` values. Read into
    /// memory, each value takes tens of bytes however small it is written
    /// (`[[],[],…]` takes about ten times its length): the bound keeps a body's
    /// memory near its size.
    pub fn parse(body: &[u8], max_values: usize) -> Result<Map<String, Value>, APIError> {
        if Params::values(body) > max_values {
            return Err(APIError::invalid(format!("the request body holds more than {max_values} JSON values")));
        }
        match serde_json::from_slice::<Value>(body) {
            Ok(Value::Object(map)) => Ok(map),
            Ok(_) => Err(APIError::invalid("the request body must be a JSON object")),
            Err(e) => Err(APIError::invalid(format!("the request body is not valid JSON: {e}"))),
        }
    }

    pub fn new(object: &'a Map<String, Value>) -> Params<'a> {
        Params { object }
    }

    /// The field, unless absent or `null`.
    pub fn get(&self, key: &str) -> Option<&'a Value> {
        self.object.get(key).filter(|v| !v.is_null())
    }

    pub fn string(&self, key: &str) -> Result<Option<&'a str>, APIError> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::String(s)) => Ok(Some(s)),
            Some(_) => Err(APIError::invalid(format!("{key} must be a string"))),
        }
    }

    pub fn bool(&self, key: &str) -> Result<Option<bool>, APIError> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(_) => Err(APIError::invalid(format!("{key} must be a boolean"))),
        }
    }

    pub fn f32(&self, key: &str) -> Result<Option<f32>, APIError> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .map(|f| f as f32)
                .filter(|f| f.is_finite())
                .map(Some)
                .ok_or_else(|| APIError::invalid(format!("{key} must be a finite number in the f32 range"))),
        }
    }

    pub fn u64(&self, key: &str) -> Result<Option<u64>, APIError> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => {
                v.as_u64().map(Some).ok_or_else(|| APIError::invalid(format!("{key} must be a non-negative integer")))
            }
        }
    }

    /// A non-negative integer that fits on this platform.
    pub fn usize(&self, key: &str) -> Result<Option<usize>, APIError> {
        self.u64(key)?
            .map(usize::try_from)
            .transpose()
            .map_err(|_| APIError::invalid(format!("{key} exceeds the largest integer supported on this platform")))
    }

    pub fn array(&self, key: &str) -> Result<Option<&'a Vec<Value>>, APIError> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Array(a)) => Ok(Some(a)),
            Some(_) => Err(APIError::invalid(format!("{key} must be an array"))),
        }
    }

    pub fn object(&self, key: &str) -> Result<Option<&'a Map<String, Value>>, APIError> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Object(o)) => Ok(Some(o)),
            Some(_) => Err(APIError::invalid(format!("{key} must be an object"))),
        }
    }

    /// A string or a list of strings (as `stop` is in the OpenAI API).
    pub fn strings(&self, key: &str) -> Result<Vec<String>, APIError> {
        match self.get(key) {
            None => Ok(Vec::new()),
            Some(Value::String(s)) => Ok(vec![s.clone()]),
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| {
                    v.as_str().map(str::to_string).ok_or_else(|| APIError::invalid(format!("{key} must hold strings")))
                })
                .collect(),
            Some(_) => Err(APIError::invalid(format!("{key} must be a string or an array of strings"))),
        }
    }

    /// `defaults` with the sampling fields of this request applied
    /// (`temperature`, `top_p`, `top_k`, `min_p`, the penalties, `seed`).
    pub fn sampler(&self, defaults: &SamplerConfig) -> Result<SamplerConfig, APIError> {
        let mut c: SamplerConfig = defaults.clone();
        if let Some(v) = self.f32("temperature")? {
            c.temperature = v;
        }
        if let Some(v) = self.f32("top_p")? {
            c.top_p = v;
        }
        if let Some(v) = self.usize("top_k")? {
            c.top_k = v;
        }
        if let Some(v) = self.f32("min_p")? {
            c.min_p = v;
        }
        if let Some(v) = self.f32("presence_penalty")? {
            c.presence_penalty = v;
        }
        if let Some(v) = self.f32("frequency_penalty")? {
            c.frequency_penalty = v;
        }
        if let Some(v) = self.f32("repetition_penalty")? {
            c.repetition_penalty = v;
        }
        if let Some(seed) = self.get("seed") {
            c.seed = Some(
                seed.as_u64()
                    .or_else(|| seed.as_i64().map(|s| s as u64))
                    .ok_or_else(|| APIError::invalid("seed must be an integer"))?,
            );
        }
        c.validate().map_err(APIError::invalid)?;
        Ok(c)
    }
}
