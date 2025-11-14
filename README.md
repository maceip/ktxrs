# ktxrs - Kotlin-to-Rust C API for LiteRT-LM

A comprehensive C API for LiteRT-LM (TensorFlow Lite Runtime for Language Models) that combines Kotlin JNI and Rust API features.

## Overview

ktxrs provides a unified C API that can be used from multiple languages (Rust, Python, etc.) to interact with LiteRT-LM language models. It combines the best features from the original Kotlin JNI implementation and the Rust API.

## Features

### Core Capabilities
- **Engine Management**: Create and configure LiteRT-LM engines with various backends (CPU, GPU, NPU)
- **Conversation API**: High-level conversational interface with chat history
- **Session API**: Low-level control over prefill and decode phases
- **Streaming Generation**: Real-time token-by-token generation with callbacks
- **Multi-modal Support**: Ready for text, image, and audio inputs
- **Process Cancellation**: Stop ongoing generation operations

### Advanced Configuration
- **Sampler Control**: Fine-tune generation with top_k, top_p, temperature, seed
- **Multi-Backend**: Separate backends for main model, vision, and audio
- **Model Caching**: Cache compiled models for faster startup
- **Logging Control**: Adjust verbosity from verbose to silent
- **Benchmarking**: Built-in performance metrics

## Building

### Prerequisites
- Bazel
- Clang/LLVM
- LiteRT dependencies (TensorFlow Lite)

### Build Commands

```bash
# Build the shared library (.so on Linux, .dylib on macOS)
bazel build --action_env=CC=clang --action_env=CXX=clang++ //ktxrs:ktxrs.so

# On macOS, also build the .dylib
bazel build --action_env=CC=clang --action_env=CXX=clang++ //ktxrs:ktxrs_dylib
```

The built library will be in `bazel-bin/ktxrs/`:
- Linux: `ktxrs.so`
- macOS: `ktxrs.dylib` (or `ktxrs.so`)

## Usage

### C API

See [ktxrs.h](ktxrs/ktxrs.h) for the full C API documentation.

```c
#include "ktxrs.h"

// Create engine
KtxrsEnginePtr engine;
KtxrsEngineConfig config = {
    .model_path = "/path/to/model.litertlm",
    .backend = KTXRS_BACKEND_GPU,
    .vision_backend = -1,
    .audio_backend = -1,
    .max_num_tokens = 2048,
    .cache_dir = "/tmp/cache",
    .enable_benchmark = true
};
Ktxrs_Engine_CreateWithConfig(&config, &engine);

// Create session for streaming
KtxrsSamplerConfig sampler = {
    .top_k = 40,
    .top_p = 0.95,
    .temperature = 0.7,
    .seed = 42
};
KtxrsSessionPtr session;
Ktxrs_Session_Create(engine, &sampler, &session);

// Generate with streaming
KtxrsInputData inputs[] = {
    Ktxrs_MakeTextInput("Tell me a story")
};
Ktxrs_Session_GenerateContentStream(session, inputs, 1, callback, user_data);

// Cleanup
Ktxrs_Session_Destroy(session);
Ktxrs_Engine_Destroy(engine);
```

### Rust Integration

See the [ACDP-LLM Migration Guide](ktxrs/ACDP_LLM_MIGRATION_GUIDE.md) for detailed Rust integration examples.

## Documentation

- [API Comparison](ktxrs/API_COMPARISON.md) - Feature comparison with old rust_api
- [Migration Guide](ktxrs/ACDP_LLM_MIGRATION_GUIDE.md) - Detailed migration instructions for Rust
- [Migration Summary](ktxrs/MIGRATION_SUMMARY.md) - Quick reference and timeline

## API Structure

### Engine API
- `Ktxrs_Engine_Create()` - Simple engine creation
- `Ktxrs_Engine_CreateWithConfig()` - Advanced configuration
- `Ktxrs_Engine_Destroy()` - Cleanup
- `Ktxrs_SetMinLogSeverity()` - Control logging
- `Ktxrs_GetVersion()` - Get library version

### Session API (Low-Level)
- `Ktxrs_Session_Create()` - Create session with sampler config
- `Ktxrs_Session_RunPrefill()` - Explicit prefill phase
- `Ktxrs_Session_RunDecode()` - Single decode step
- `Ktxrs_Session_GenerateContent()` - Combined prefill+decode
- `Ktxrs_Session_GenerateContentStream()` - Streaming with callbacks
- `Ktxrs_Session_CancelProcess()` - Cancel generation
- `Ktxrs_Session_Destroy()` - Cleanup

### Conversation API (High-Level)
- `Ktxrs_Conversation_Create()` - Create conversation
- `Ktxrs_Conversation_SendMessage()` - Send message (blocking)
- `Ktxrs_Conversation_SendMessageAsync()` - Async with callbacks
- `Ktxrs_Conversation_CancelProcess()` - Cancel generation
- `Ktxrs_Conversation_GetBenchmarkInfo()` - Performance metrics
- `Ktxrs_Conversation_Destroy()` - Cleanup

## Performance

### Streaming
- True token-by-token streaming from C++ layer
- No artificial delays
- Real-time response as tokens are generated

### Caching
- Compiled model caching for faster startup
- 2-10x faster model loading on cache hit

### Benchmarking
- Time-to-first-token (TTFT)
- Tokens per second
- Prefill/decode phase timing
- Total generation duration

## License

See LICENSE file in the repository.

## Contributing

Contributions are welcome! Please see the migration guides for examples of how to use the API.

## Related Projects

- [LiteRT-LM](https://github.com/google-ai-edge/LiteRT) - TensorFlow Lite Runtime for Language Models
- [acdp-llm](https://github.com/kontext-dev/auth-research) - Rust integration using ktxrs

## Status

This is an active project extracted from the LiteRT-LM repository. The API is stable and production-ready.
