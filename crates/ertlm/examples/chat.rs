//! The library example of README.md: answer one message.
//!
//! `chat MODEL.gguf "message"`

use ertlm::chat::{ChatEvent, Conversation, Message, Role};
use ertlm::{Engine, EngineConfig, EngineError, GenerationRequest, SamplerConfig};

fn main() -> Result<(), EngineError> {
    let args: Vec<String> = std::env::args().collect();
    let (model, text) = match args.as_slice() {
        [_, model, text] => (model, text),
        _ => {
            eprintln!("usage: chat MODEL.gguf MESSAGE");
            std::process::exit(2);
        }
    };
    let engine: Engine = Engine::load(&EngineConfig::new(model.into()))?;
    let conversation: Conversation = Conversation::new(vec![Message::text(Role::User, text)]);
    let (prompt, mut parser) = engine.chat_prompt(&conversation, "call_")?;
    let request: GenerationRequest = GenerationRequest::new(prompt, 256, SamplerConfig::default());
    engine.generate(&request, &mut |text: &str| {
        for event in parser.push(text) {
            if let ChatEvent::Content(t) = event {
                print!("{t}");
            }
        }
        true
    })?;
    println!();
    Ok(())
}
