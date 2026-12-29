//! Passes in little memory. Alone in its process: what a device that uses the
//! host's memory may take is counted for the whole process.

mod common;

use std::sync::Arc;

use common::Devices;
use common::engine::Fixture;
use ertlm::{
    Architectures, Backend, DeviceChoice, Engine, EngineConfig, EngineError, GenerationRequest, SamplerConfig, Weights,
};
use ertlm_gguf::{GGUFLimits, GGUFSplit};

/// Where the memory of a device suffices for short passes only, a prompt that
/// asks for long ones is answered all the same.
#[test]
fn a_prompt_goes_on_in_shorter_passes_when_memory_runs_out() {
    let path = Fixture::model();
    let prompt: Vec<u32> = (0..400).map(|i| (i * 31 + 7) % 256).collect();
    for info in Devices::all() {
        let config = |chunk: usize, memory: usize| {
            let mut config = EngineConfig::new(path.clone());
            config.device_options.threads = Some(2);
            config.device = DeviceChoice::Interface(info.backend, 0);
            config.prefill_chunk = Some(chunk);
            config.draft_tokens = 0;
            // (With every weight left to the host, the limit is the passes' alone.)
            config.device_options.reserve = Some(usize::MAX);
            config.device_options.kv_floor = 0;
            config.device_options.memory = Some(memory);
            config
        };
        let request =
            GenerationRequest::new(prompt.clone(), 4, SamplerConfig { temperature: 0.0, ..SamplerConfig::default() });
        let run = |config: &EngineConfig| {
            let mut text = String::new();
            let engine = Engine::load(config)?;
            engine.generate(&request, &mut |t| {
                text.push_str(t);
                true
            })?;
            Ok::<String, EngineError>(text)
        };
        let whole = run(&config(512, 1 << 30)).unwrap();
        let mut shortened = 0;
        // Where the device uses the host's memory, a chunk of cache pages counts
        // too: 32 MiB, and an eighth of the limit stays free.
        let base: usize = if info.unified_memory { 36 << 20 } else { 0 };
        for memory in (1..16).map(|i| base + (i << 18)) {
            // One pass over the prompt, without an engine to divide it.
            let one = Backend::open(DeviceChoice::Interface(info.backend, 0), config(512, memory).device_options)
                .map_err(EngineError::from)
                .and_then(|backend| {
                    let split = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default())?;
                    let model = Architectures::load(&Weights::new(Arc::new(split))?, Arc::new(backend))?;
                    model.new_sequence(512)?.forward(&prompt)
                });
            let short = run(&config(64, memory));
            let long = run(&config(512, memory));
            assert!(long.is_ok() || short.is_err(), "{}: {memory} bytes: {long:?}, {short:?}", info.name);
            if let Ok(text) = long {
                assert_eq!(text, whole, "{}: {memory} bytes", info.name);
                shortened += usize::from(matches!(one, Err(EngineError::OutOfMemory(_))));
            }
        }
        assert!(shortened > 0, "{}: no limit was too small for the whole prompt alone", info.name);
    }
    std::fs::remove_file(path).unwrap();
}
