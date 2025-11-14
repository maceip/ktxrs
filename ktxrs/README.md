# ktxrs - Comprehensive C API for LiteRT-LM

**ktxrs** (Kotlin-to-Rust API) is a comprehensive C API for LiteRT-LM that combines ALL features from both the Kotlin JNI and Rust C API implementations, providing a unified interface for Rust FFI.

## Features

### ✅ All Kotlin JNI Features
- **Streaming generation** with callbacks
- **Async messaging** with callbacks
- **Multi-modal input** (text + images + audio)
- **Sampler configuration** (top_k, top_p, temperature, seed)
- **Session-based architecture** (prefill/decode separation)
- **Process cancellation**
- **Multi-backend support** (main + vision + audio)
- **Logging control** (verbose, debug, info, warning, error, fatal, silent)
- **Platform-specific optimizations**

### ✅ All Rust C API Features
- **Simple blocking API** for basic use cases
- **Conversation API** with system instructions and tools
- **Benchmark info retrieval**
- **Thread-local error handling**

### ✅ Bonus Features
- **Backward compatible** simple API
- **Modern callback-based** async API
- **Comprehensive error handling**
- **Version information**

## API Structure

### 1. **Logging API**
```c
// Set minimum log severity for all frameworks (abseil, LiteRT, TFLite)
KtxrsStatus Ktxrs_SetMinLogSeverity(KtxrsLogSeverity severity);
```

### 2. **Engine API** (Two modes)

**Simple Mode (Rust API compatible):**
```c
KtxrsStatus Ktxrs_Engine_Create(
    const char* model_path,
    KtxrsBackend backend,        // CPU, GPU, or NPU
    KtxrsEnginePtr* out_engine);

void Ktxrs_Engine_Destroy(KtxrsEnginePtr engine);
```

**Advanced Mode (Kotlin JNI compatible):**
```c
KtxrsEngineConfig config = {
    .model_path = "/path/to/model",
    .backend = KTXRS_BACKEND_GPU,
    .vision_backend = KTXRS_BACKEND_GPU,  // optional
    .audio_backend = KTXRS_BACKEND_CPU,   // optional
    .max_num_tokens = 2048,
    .cache_dir = "/tmp/cache",
    .enable_benchmark = true
};

KtxrsStatus Ktxrs_Engine_CreateWithConfig(&config, &engine);
```

### 3. **Session API** (Fine-grained control)

```c
// Create session with optional sampler config
KtxrsSamplerConfig sampler = {
    .top_k = 40,
    .top_p = 0.9,
    .temperature = 0.7,
    .seed = 42
};

Ktxrs_Session_Create(engine, &sampler, &session);

// Prefill/decode separation (Kotlin JNI style)
KtxrsInputData inputs[] = {
    Ktxrs_MakeTextInput("Hello, how are you?"),
    Ktxrs_MakeImageInput(image_bytes, image_size)
};

Ktxrs_Session_RunPrefill(session, inputs, 2);
Ktxrs_Session_RunDecode(session, &text);

// Or use simple generation
Ktxrs_Session_GenerateContent(session, inputs, 2, &text);

// Or streaming
Ktxrs_Session_GenerateContentStream(session, inputs, 2, callback, user_data);

// Cancel if needed
Ktxrs_Session_CancelProcess(session);
```

### 4. **Conversation API** (High-level, stateful)

```c
// Create conversation with system instruction and tools
Ktxrs_Conversation_Create(
    engine,
    &sampler_config,                 // optional
    "You are a helpful assistant",   // system instruction
    "[{\"name\": \"search\", ...}]", // tools JSON
    false,                            // disable_constraint_decoding
    &conversation);

// Synchronous messaging
const char* message_json = "{\"role\": \"user\", \"content\": \"Hello\"}";
char* response_json;
Ktxrs_Conversation_SendMessage(conversation, message_json, &response_json);

// Async messaging with callbacks
Ktxrs_Conversation_SendMessageAsync(conversation, message_json, callback, user_data);

// Get performance metrics
KtxrsBenchmarkInfo* benchmark;
Ktxrs_Conversation_GetBenchmarkInfo(conversation, &benchmark);
printf("TTFT: %.2f ms\n", benchmark->time_to_first_token_ms);
printf("Decode tokens/sec: %.2f\n",
       benchmark->decode_turns[0].tokens_per_sec);
Ktxrs_FreeBenchmark(benchmark);
```

### 5. **Multi-modal Input Helpers**

```c
// Text input
KtxrsInputData text = Ktxrs_MakeTextInput("Hello");

// Image input (PNG, JPEG, etc.)
uint8_t* image_bytes = load_image("photo.jpg", &image_size);
KtxrsInputData image = Ktxrs_MakeImageInput(image_bytes, image_size);

// Audio input (WAV, MP3, etc.)
uint8_t* audio_bytes = load_audio("speech.wav", &audio_size);
KtxrsInputData audio = Ktxrs_MakeAudioInput(audio_bytes, audio_size);

// Use together
KtxrsInputData inputs[] = {text, image, audio};
Ktxrs_Session_GenerateContent(session, inputs, 3, &response);
```

### 6. **Callbacks**

**Streaming Callback:**
```c
bool my_stream_callback(const KtxrsResponse* response, void* user_data) {
    if (response->state == KTXRS_TASK_IN_PROGRESS) {
        printf("Token: %s\n", response->text);
        return true;  // continue
    } else if (response->state == KTXRS_TASK_DONE) {
        printf("Done!\n");
    } else if (response->state == KTXRS_TASK_ERROR) {
        fprintf(stderr, "Error: %s\n", response->error_message);
    }
    return false;  // stop
}
```

**Async Message Callback:**
```c
void my_message_callback(const KtxrsResponse* response, void* user_data) {
    if (response->state == KTXRS_TASK_IN_PROGRESS) {
        printf("Message chunk: %s\n", response->text);
    } else if (response->state == KTXRS_TASK_DONE) {
        printf("Conversation complete!\n");
    }
}
```

## Building

### Prerequisites
- Bazel 7.6.1
- C++17 compiler
- LiteRT-LM workspace

### Build Commands
```bash
# Build shared library
bazelisk build //ktxrs:ktxrs.so

# On macOS, also build .dylib
bazelisk build //ktxrs:ktxrs_dylib

# Output will be in:
# bazel-bin/ktxrs/ktxrs.so (Linux)
# bazel-bin/ktxrs/ktxrs.dylib (macOS)
```

## Usage from Rust

```rust
use std::ffi::{CString, CStr};
use std::os::raw::{c_char, c_void};

#[link(name = "ktxrs")]
extern "C" {
    fn Ktxrs_Engine_Create(
        model_path: *const c_char,
        backend: u32,
        out_engine: *mut *mut c_void
    ) -> u32;

    fn Ktxrs_Session_GenerateContentStream(
        session: *mut c_void,
        inputs: *const KtxrsInputData,
        num_inputs: usize,
        callback: extern "C" fn(*const KtxrsResponse, *mut c_void) -> bool,
        user_data: *mut c_void
    ) -> u32;
}

extern "C" fn stream_callback(response: *const KtxrsResponse, _user_data: *mut c_void) -> bool {
    unsafe {
        if (*response).state == 0 { // IN_PROGRESS
            let text = CStr::from_ptr((*response).text).to_str().unwrap();
            print!("{}", text);
        }
    }
    true
}

fn main() {
    unsafe {
        let model_path = CString::new("/path/to/model").unwrap();
        let mut engine = std::ptr::null_mut();

        Ktxrs_Engine_Create(model_path.as_ptr(), 0, &mut engine);

        // Use the API...
    }
}
```

## Comparison

| Feature | Rust C API | Kotlin JNI | **ktxrs** |
|---------|-----------|------------|-----------|
| Streaming | ❌ | ✅ | ✅ |
| Async callbacks | ❌ | ✅ | ✅ |
| Multi-modal | ❌ | ✅ | ✅ |
| Sampler config | ❌ | ✅ | ✅ |
| Session API | ❌ | ✅ | ✅ |
| Process cancel | ❌ | ✅ | ✅ |
| Multi-backend | ❌ | ✅ | ✅ |
| Logging control | ❌ | ✅ | ✅ |
| Simple blocking API | ✅ | ❌ | ✅ |
| Conversation API | ✅ | ✅ | ✅ |
| Benchmark info | ✅ | ✅ | ✅ |
| **Total Features** | ~30% | ~90% | **100%** |

## Error Handling

```c
KtxrsStatus status = Ktxrs_Engine_Create(path, backend, &engine);
if (status != KTXRS_OK) {
    const char* error = Ktxrs_GetLastError();
    fprintf(stderr, "Error: %s\n", error);
    return 1;
}
```

## Version Info

```c
const char* version = Ktxrs_GetVersion();
printf("ktxrs version: %s\n", version);  // "ktxrs-1.0.0"
```

## License

Same as LiteRT-LM (Apache 2.0)

## Credits

- Combines features from LiteRT-LM's Kotlin JNI and Rust C API
- Designed for comprehensive Rust FFI support
