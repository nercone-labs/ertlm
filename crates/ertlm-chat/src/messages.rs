use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Who wrote a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    /// OpenAI's newer name for system instructions; formats that know no
    /// developer role treat it as system.
    Developer,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::Developer => "developer",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// A part of a message's content.
#[derive(Clone, Debug, PartialEq)]
pub enum ContentPart {
    Text(String),
    /// An image, as raw encoded bytes (PNG, JPEG, ...) with its media type.
    Image {
        media_type: String,
        data: Vec<u8>,
    },
}

/// A tool invocation the assistant made.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// The arguments, a JSON object.
    pub arguments: Map<String, Value>,
}

/// A tool the model may call, described by a JSON Schema of its arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    /// JSON Schema of the arguments object.
    pub parameters: Value,
}

impl Tool {
    /// The schema type of argument `name` (`"string"`, `"integer"`, ...), if
    /// the schema gives one.
    pub fn argument_type(&self, name: &str) -> Option<&str> {
        self.parameters.get("properties")?.get(name)?.get("type")?.as_str()
    }

    /// The schemas [`Tool::argument_types`] reads for one argument at most.
    pub const MAX_SCHEMAS: usize = 256;

    /// The schema types of argument `name`: the one its schema gives, or
    /// each of a list of them (`["string", "null"]`). A schema without a
    /// type may take one from the values it lists (`enum`, `const`), from
    /// the schemas it is made of (`anyOf`, `oneOf`, `allOf`) and from the
    /// one it refers to in the same document (`$ref`). None if there is no
    /// type to be found this way, or too far away.
    pub fn argument_types(&self, name: &str) -> Vec<&str> {
        let mut types: Vec<&str> = Vec::new();
        let mut add = |name| {
            if !types.contains(&name) {
                types.push(name);
            }
        };
        // Schemas can refer to each other in circles: each is read once.
        let mut schemas: Vec<&Value> =
            self.parameters.get("properties").and_then(|p| p.get(name)).into_iter().collect();
        let mut read: usize = 0;
        while let Some(&schema) = schemas.get(read) {
            read += 1;
            if read > Tool::MAX_SCHEMAS {
                return Vec::new();
            }
            match schema.get("type") {
                Some(Value::String(one)) => {
                    add(one);
                    continue;
                }
                Some(Value::Array(several)) => {
                    several.iter().filter_map(Value::as_str).for_each(&mut add);
                    continue;
                }
                _ => {}
            }
            let values = schema.get("enum").and_then(Value::as_array).into_iter().flatten();
            values.chain(schema.get("const")).for_each(|value| add(Tool::type_of(value)));
            let parts = ["anyOf", "oneOf", "allOf"].iter().filter_map(|key| schema.get(key)?.as_array()).flatten();
            let target = schema.get("$ref").and_then(Value::as_str).and_then(|r| r.strip_prefix('#'));
            for part in parts.chain(target.and_then(|pointer| self.parameters.pointer(pointer))) {
                if schemas.len() <= Tool::MAX_SCHEMAS && !schemas.iter().any(|known| std::ptr::eq(*known, part)) {
                    schemas.push(part);
                }
            }
        }
        types
    }

    /// The JSON Schema type of `value`.
    pub fn type_of(value: &Value) -> &'static str {
        match value {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(n) if n.is_f64() => "number",
            Value::Number(_) => "integer",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        }
    }

    /// The tool in OpenAI's `{"type": "function", "function": {...}}` form,
    /// which chat templates expect.
    pub fn to_openai_json(&self) -> Value {
        let mut function: Map<String, Value> = Map::new();
        function.insert("name".into(), Value::String(self.name.clone()));
        if let Some(d) = &self.description {
            function.insert("description".into(), Value::String(d.clone()));
        }
        function.insert("parameters".into(), self.parameters.clone());
        let mut tool: Map<String, Value> = Map::new();
        tool.insert("type".into(), Value::String("function".into()));
        tool.insert("function".into(), Value::Object(function));
        Value::Object(tool)
    }
}

/// One message of a conversation.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentPart>,
    /// The assistant's reasoning (thinking) before its answer.
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    /// For a tool result: the call it answers.
    pub tool_call_id: Option<String>,
    /// For a tool result: the tool's name, when the API gives it.
    pub name: Option<String>,
}

impl Message {
    pub fn text(role: Role, text: &str) -> Message {
        Message {
            role,
            content: vec![ContentPart::Text(text.to_string())],
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    /// The text parts joined (images left out).
    pub fn joined_text(&self) -> String {
        self.content
            .iter()
            .filter_map(|p: &ContentPart| match p {
                ContentPart::Text(t) => Some(t.as_str()),
                ContentPart::Image { .. } => None,
            })
            .collect()
    }

    pub fn has_images(&self) -> bool {
        self.content.iter().any(|p: &ContentPart| matches!(p, ContentPart::Image { .. }))
    }
}

/// How hard the model should think, where the model supports levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Off => "off",
            ReasoningEffort::Minimal => "minimal",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::Max => "max",
        }
    }

    pub fn parse(s: &str) -> Option<ReasoningEffort> {
        Some(match s {
            "off" | "none" => ReasoningEffort::Off,
            "minimal" => ReasoningEffort::Minimal,
            "low" => ReasoningEffort::Low,
            "medium" => ReasoningEffort::Medium,
            "high" => ReasoningEffort::High,
            "xhigh" => ReasoningEffort::XHigh,
            "max" => ReasoningEffort::Max,
            _ => return None,
        })
    }
}

/// A conversation to turn into a prompt.
#[derive(Clone, Debug, Default)]
pub struct Conversation {
    pub messages: Vec<Message>,
    pub tools: Vec<Tool>,
    /// Whether the model should think first. `None`: the model's default.
    pub thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Whether reasoning of earlier turns is kept in the prompt. `None`: the
    /// model's default.
    pub preserve_thinking: Option<bool>,
    /// End the prompt with the opening of an assistant turn.
    pub add_generation_prompt: bool,
    /// Further template variables (`chat_template_kwargs`).
    pub extra: Map<String, Value>,
}

impl Conversation {
    /// `messages`, to be answered by the assistant: the model's defaults for
    /// thinking and the rest, no tools.
    pub fn new(messages: Vec<Message>) -> Conversation {
        Conversation { messages, add_generation_prompt: true, ..Conversation::default() }
    }

    pub fn tool(&self, name: &str) -> Option<&Tool> {
        self.tools.iter().find(|t: &&Tool| t.name == name)
    }
}
