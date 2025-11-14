# Migration Summary: acdp-llm → ktxrs

## Quick Reference

### Files to Modify
1. **`build.rs`** - Change library name from `litert_lm_rust_api` to `ktxrs`
2. **`src/litert_wrapper.rs`** - Complete FFI rewrite (~1500 lines)
3. **`src/streaming.rs`** - Replace simulated streaming with real streaming
4. **`src/service.rs`** - Add cancellation support
5. **`src/config.rs`** - Add new configuration options

### Key Changes

#### 1. Library Linking (build.rs)
```diff
- let lib_path = format!("{}/bazel-bin/rust_api", litert_path);
- println!("cargo:rustc-link-lib=dylib=litert_lm_rust_api");
+ let lib_path = format!("{}/bazel-bin/ktxrs", litert_path);
+ println!("cargo:rustc-link-lib=dylib=ktxrs");
```

#### 2. FFI Function Names
```diff
- LiteRtLmEngine_Create()
- LiteRtLmConversation_SendMessage()
+ Ktxrs_Engine_Create() / Ktxrs_Engine_CreateWithConfig()
+ Ktxrs_Conversation_SendMessage()
```

#### 3. New Enums
```rust
// Add NPU backend support
enum LiteRTBackend {
    Cpu,
    Gpu,
    Npu,  // NEW!
}

// Add log levels
enum LogSeverity {
    Verbose, Debug, Info, Warning, Error, Fatal, Silent
}
```

#### 4. New Structs
```rust
// Sampler configuration
struct SamplerConfig {
    top_k: i32,
    top_p: f64,
    temperature: f64,
    seed: i32,
}

// Engine configuration
struct EngineConfig {
    model_path: String,
    backend: LiteRTBackend,
    vision_backend: Option<LiteRTBackend>,  // NEW!
    audio_backend: Option<LiteRTBackend>,   // NEW!
    max_num_tokens: Option<i32>,            // NEW!
    cache_dir: Option<String>,              // NEW!
    enable_benchmark: bool,                 // NEW!
}
```

#### 5. New API: Session (Low-Level)
```rust
// NEW! Fine-grained control over generation
let session = LiteRTSession::new(&engine, Some(&sampler))?;
session.run_prefill("prompt")?;
let token = session.run_decode()?;

// NEW! True streaming
session.generate_streaming("prompt", |token| {
    println!("{}", token);  // Real-time!
    true  // continue
})?;
```

#### 6. Enhanced Conversation API
```rust
// NEW! JSON-based messages
conversation.send_message_json(r#"{"role":"user","content":"hi"}"#)?;

// NEW! Async with callbacks
conversation.send_message_async(msg, |response| {
    println!("{}", response);
})?;

// NEW! Cancellation
conversation.cancel()?;
```

---

## Backward Compatibility

All old APIs are preserved by forwarding to new ktxrs calls:

```rust
// OLD API - Still works!
let engine = LiteRTEngine::new("/path/to/model", LiteRTBackend::Gpu)?;
let conversation = engine.create_conversation()?;
let response = conversation.send_user_message("Hello")?;

// NEW API - More power!
let config = EngineConfig::new("/path/to/model", LiteRTBackend::Npu)
    .with_cache_dir("/tmp/cache")
    .with_max_tokens(2048);
let engine = LiteRTEngine::with_config(config)?;

let sampler = SamplerConfig {
    top_k: 50,
    top_p: 0.9,
    temperature: 0.8,
    seed: 42,
};
let conversation = engine.create_conversation_ex(
    Some(&sampler),
    Some("You are helpful"),
    None,
    false,
)?;
```

---

## Major Benefits

### 1. True Streaming (Biggest Win!)
**Before (Simulated):**
```rust
// Word-by-word with 5ms sleep
let response = conversation.send_user_message(prompt)?;
for word in response.split_whitespace() {
    tx.send(word).await?;
    tokio::time::sleep(Duration::from_millis(5)).await;
}
```

**After (Real Streaming):**
```rust
// True token-by-token from C++
session.generate_streaming(prompt, |token| {
    tx.blocking_send(token.to_string()).is_ok()
})?;
```

**Impact:**
- ⚡ **Lower latency**: No artificial delays
- ⚡ **Better UX**: Immediate response
- ⚡ **Accurate timing**: Reflects real generation speed

### 2. Process Cancellation
```rust
// Cancel long-running generation
handle.cancel().await?;
conversation.cancel()?;
session.cancel()?;
```

### 3. Advanced Configuration
```rust
// Cache compiled models for faster startup
let config = EngineConfig::new(model_path, backend)
    .with_cache_dir("/tmp/litert_cache");

// Control generation parameters
let sampler = SamplerConfig {
    temperature: 0.7,  // Creativity
    top_p: 0.95,       // Nucleus sampling
    top_k: 40,         // Top-K sampling
    seed: 42,          // Reproducibility
};

// Use different backends per modality
let config = config
    .with_vision_backend(LiteRTBackend::Gpu)
    .with_audio_backend(LiteRTBackend::Npu);
```

### 4. Logging Control
```rust
// Reduce noise in production
LiteRTEngine::set_log_level(LogSeverity::Warning)?;

// Debug mode
LiteRTEngine::set_log_level(LogSeverity::Verbose)?;
```

### 5. Multi-Modal Support (Future)
```rust
// Ready for image/audio inputs when models support it
let inputs = vec![
    InputData::text("What's in this image?"),
    InputData::image(&image_bytes),
];
session.generate_with_inputs(&inputs)?;
```

---

## Migration Timeline

### Phase 1: Core Migration (1 day)
- [ ] Update `build.rs` library linking
- [ ] Rewrite FFI declarations in `litert_wrapper.rs`
- [ ] Update `LiteRTEngine::new()` to use `Ktxrs_Engine_Create()`
- [ ] Update `LiteRTConversation::send_message()` to use ktxrs
- [ ] Test basic functionality

### Phase 2: Add New Features (1 day)
- [ ] Add `SamplerConfig` struct and methods
- [ ] Add `EngineConfig` struct and builder
- [ ] Add `LiteRTSession` for low-level API
- [ ] Add `LogSeverity` and `set_log_level()`
- [ ] Update `config.rs` with new options

### Phase 3: Streaming & Async (0.5 day)
- [ ] Replace `streaming.rs` with true streaming
- [ ] Add async conversation methods
- [ ] Add cancellation support
- [ ] Test streaming performance

### Phase 4: Testing & Polish (0.5 day)
- [ ] Test backward compatibility
- [ ] Test new features
- [ ] Benchmark improvements
- [ ] Update documentation

**Total Time:** 3 days

---

## Testing Checklist

### Backward Compatibility
- [ ] Old `LiteRTEngine::new()` works
- [ ] Old `create_conversation()` works
- [ ] Old `send_user_message()` works
- [ ] Old `get_benchmark_info()` works
- [ ] Existing tests pass

### New Features
- [ ] `EngineConfig` builder works
- [ ] `SamplerConfig` affects generation
- [ ] Session API works (prefill/decode)
- [ ] True streaming delivers tokens in real-time
- [ ] Cancellation stops generation
- [ ] Log level control works
- [ ] Cache directory improves startup time
- [ ] NPU backend works (if available)

### Performance
- [ ] Streaming latency improved vs word-by-word simulation
- [ ] Benchmark shows expected throughput
- [ ] Cache reduces model load time
- [ ] No regressions in existing functionality

---

## Common Issues

### 1. Library Not Found
```
error: linking with `cc` failed
ld: library not found for -lktxrs
```

**Fix:** Update `LITERT_LM_PATH` environment variable:
```bash
export LITERT_LM_PATH=/home/mac/kompressor/LiteRT-LM
```

### 2. Symbol Not Found
```
Symbol not found: _Ktxrs_Engine_Create
```

**Fix:** Ensure ktxrs.so is built:
```bash
cd /home/mac/kompressor/LiteRT-LM
bazel build --action_env=CC=clang --action_env=CXX=clang++ //ktxrs:ktxrs.so
```

### 3. Callback Crashes
```
SIGSEGV in stream callback
```

**Fix:** Ensure callback lifetime is managed correctly:
```rust
// Box callback for FFI
let boxed = Box::new(callback);
let user_data = Box::into_raw(boxed) as *mut std::ffi::c_void;

// Clean up after use
unsafe { Box::from_raw(user_data as *mut Box<dyn FnMut(&str) -> bool>) };
```

### 4. JSON Parse Errors
```
Error: Failed to parse message JSON
```

**Fix:** Use proper JSON format:
```rust
// Correct
let msg = r#"{"role": "user", "content": "Hello"}"#;

// Wrong
let msg = "Hello";  // Not JSON
```

---

## Performance Expectations

### Streaming Latency
- **Old (simulated):** 5ms per word + generation time
- **New (true):** Generation time only
- **Improvement:** ~50-200ms faster time-to-first-token

### Throughput
- **Old:** Same as new (limited by model, not API)
- **New:** Same + ability to cancel early
- **Improvement:** Can stop wasted computation

### Cache Hit
- **Old:** No cache, full model load every time
- **New:** Cache compiled models
- **Improvement:** 2-10x faster startup on repeated loads

### Memory
- **Old:** Full model in memory
- **New:** Same + small cache overhead
- **Impact:** <5% increase

---

## Code Examples

### Before (Old API)
```rust
// Basic usage
let engine = LiteRTEngine::new("/path/to/model.litertlm", LiteRTBackend::Gpu)?;
let conversation = engine.create_conversation_with_system(
    Some("You are helpful")
)?;

// Simulated streaming
let mut stream = generate_streaming(&conversation, "Tell me a story").await?;
while let Some(word) = stream.next().await {
    print!("{}", word);  // 5ms delay between words
}
```

### After (New API)
```rust
// Advanced configuration
let config = EngineConfig::new("/path/to/model.litertlm", LiteRTBackend::Npu)
    .with_cache_dir("/tmp/cache")
    .with_max_tokens(2048)
    .with_benchmark(true);

let engine = LiteRTEngine::with_config(config)?;

let sampler = SamplerConfig {
    top_k: 50,
    top_p: 0.9,
    temperature: 0.7,
    seed: 42,
};

let conversation = engine.create_conversation_ex(
    Some(&sampler),
    Some("You are helpful"),
    None,
    false,
)?;

// True streaming
let session = LiteRTSession::new(&engine, Some(&sampler))?;
session.generate_streaming("Tell me a story", |token| {
    print!("{}", token);  // Real-time!
    true
})?;

// Or async
conversation.send_message_async(
    r#"{"role":"user","content":"Hello"}"#,
    |response| println!("{}", response)
)?;
```

---

## Next Steps

1. **Read Full Migration Guide:** See `ACDP_LLM_MIGRATION_GUIDE.md` for detailed code examples
2. **Review API Comparison:** See `API_COMPARISON.md` for feature matrix
3. **Start with Phase 1:** Update library linking and basic FFI
4. **Test Incrementally:** Verify each phase before moving to next
5. **Benchmark:** Measure streaming improvements

---

## Questions?

See:
- `ACDP_LLM_MIGRATION_GUIDE.md` - Detailed migration with code
- `API_COMPARISON.md` - Feature comparison table
- `README.md` - ktxrs API documentation
- `/home/mac/kompressor/LiteRT-LM/ktxrs/ktxrs.h` - C API reference
