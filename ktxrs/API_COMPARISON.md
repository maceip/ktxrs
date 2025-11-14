# API Comparison: Old rust_api vs New ktxrs

## Overview
This document compares the old `litert_lm_c_api` (in rust_api folder) with the new comprehensive `ktxrs` API.

## Summary of Changes

### ✅ Preserved Capabilities (All Old Features Maintained)
The new ktxrs API includes **all** capabilities from the old API, plus many new features.

### 🆕 New Capabilities in ktxrs

#### 1. **Session API (Low-level Control)**
**Missing in Old API** - The old API only had high-level Conversation API.

ktxrs adds fine-grained control:
- `Ktxrs_Session_Create()` - Create sessions with custom sampler config
- `Ktxrs_Session_RunPrefill()` - Explicit prefill phase control
- `Ktxrs_Session_RunDecode()` - Single-step decode control
- `Ktxrs_Session_GenerateContent()` - Combined prefill+decode
- `Ktxrs_Session_GenerateContentStream()` - **Streaming generation with callbacks**
- `Ktxrs_Session_CancelProcess()` - Cancel ongoing generation

**Use Case**: For applications needing fine control over prefill/decode phases or streaming output.

#### 2. **Streaming Support**
**Missing in Old API** - Old API only supported blocking calls.

ktxrs adds:
- `Ktxrs_Session_GenerateContentStream()` - Token-by-token streaming with callbacks
- `Ktxrs_Conversation_SendMessageAsync()` - Async conversation with callbacks
- `KtxrsStreamCallback` - User callback for streaming tokens
- `KtxrsMessageCallback` - User callback for async messages
- `KtxrsResponse` with `KtxrsTaskState` - Progress tracking

**Use Case**: Real-time UIs, streaming responses, cancellable operations.

#### 3. **Multi-modal Input Support**
**Missing in Old API** - Old API only supported text messages.

ktxrs adds:
- `KtxrsInputData` - Multi-modal input types
- `KTXRS_INPUT_TEXT` - Text input
- `KTXRS_INPUT_IMAGE` - Image input (binary data)
- `KTXRS_INPUT_AUDIO` - Audio input (binary data)
- Helper functions: `Ktxrs_MakeTextInput()`, `Ktxrs_MakeImageInput()`, `Ktxrs_MakeAudioInput()`

**Use Case**: Vision models, audio models, multi-modal LLMs.

#### 4. **Advanced Sampler Configuration**
**Missing in Old API** - Old API used default sampler config only.

ktxrs adds:
- `KtxrsSamplerConfig` structure
  - `top_k` - Top-K sampling parameter
  - `top_p` - Nucleus sampling parameter
  - `temperature` - Temperature control
  - `seed` - Random seed for reproducibility

**Use Case**: Fine-tuning generation behavior, reproducible outputs.

#### 5. **Multi-Backend Support**
**Enhanced in ktxrs** - Old API had CPU/GPU for main model only.

ktxrs adds:
- `KtxrsEngineConfig` with separate backend settings:
  - `backend` - Main model backend
  - `vision_backend` - Vision model backend (optional)
  - `audio_backend` - Audio model backend (optional)
- `KTXRS_BACKEND_NPU` - NPU backend support

**Use Case**: Hybrid execution (e.g., main model on NPU, vision on GPU).

#### 6. **Advanced Engine Configuration**
**Missing in Old API** - Old API had minimal engine config.

ktxrs adds:
- `KtxrsEngineConfig` structure:
  - `max_num_tokens` - Control max token limit
  - `cache_dir` - Compiled model cache directory
  - `enable_benchmark` - Enable/disable benchmarking
- `Ktxrs_Engine_CreateWithConfig()` - Full configuration control

**Use Case**: Performance optimization, disk caching, custom limits.

#### 7. **Logging Control**
**Missing in Old API**

ktxrs adds:
- `Ktxrs_SetMinLogSeverity()` - Control logging level
- `KtxrsLogSeverity` enum (VERBOSE, DEBUG, INFO, WARNING, ERROR, FATAL, SILENT)
- Controls all logging frameworks (absl, litert, tflite)

**Use Case**: Debugging, production deployments with minimal logs.

#### 8. **Enhanced Conversation API**
**Enhanced in ktxrs** - Old API had basic conversation creation.

ktxrs adds:
- `disable_constraint_decoding` parameter
- JSON-based message format (more flexible than role/content pairs)
- Full JSON response (not just extracted text)
- `Ktxrs_Conversation_SendMessageAsync()` - Async with callbacks
- `Ktxrs_Conversation_CancelProcess()` - Cancel ongoing operations

#### 9. **Version Information**
**Missing in Old API**

ktxrs adds:
- `Ktxrs_GetVersion()` - Get library version string

## Feature Comparison Table

| Feature | Old API (rust_api) | New API (ktxrs) | Status |
|---------|-------------------|-----------------|--------|
| **Engine Creation** | ✅ Basic | ✅ Advanced with config | Enhanced |
| **Conversation API** | ✅ Basic | ✅ Enhanced with async | Enhanced |
| **Session API** | ❌ | ✅ Full support | **NEW** |
| **Streaming Support** | ❌ | ✅ Full support | **NEW** |
| **Async Operations** | ❌ | ✅ Full support | **NEW** |
| **Multi-modal Input** | ❌ Text only | ✅ Text/Image/Audio | **NEW** |
| **Sampler Config** | ❌ Default only | ✅ Full control | **NEW** |
| **Multi-Backend** | ✅ CPU/GPU | ✅ CPU/GPU/NPU + per-modality | Enhanced |
| **Benchmarking** | ✅ Basic | ✅ Same | Preserved |
| **Cache Control** | ❌ | ✅ Cache directory | **NEW** |
| **Token Limits** | ❌ Default | ✅ Configurable | **NEW** |
| **Logging Control** | ❌ | ✅ Full control | **NEW** |
| **Process Cancellation** | ❌ | ✅ Session & Conversation | **NEW** |
| **Version Info** | ❌ | ✅ Yes | **NEW** |

## Migration Notes

### Old API → ktxrs Mapping

#### Engine Creation
```c
// Old API
LiteRtLmEngine_Create(model_path, LITERT_LM_BACKEND_GPU, &engine);

// New ktxrs (simple)
Ktxrs_Engine_Create(model_path, KTXRS_BACKEND_GPU, &engine);

// New ktxrs (advanced)
KtxrsEngineConfig config = {
  .model_path = model_path,
  .backend = KTXRS_BACKEND_GPU,
  .vision_backend = -1,
  .audio_backend = -1,
  .max_num_tokens = 2048,
  .cache_dir = "/tmp/cache",
  .enable_benchmark = true
};
Ktxrs_Engine_CreateWithConfig(&config, &engine);
```

#### Conversation Creation
```c
// Old API
LiteRtLmConversation_CreateWithTools(engine, "You are helpful", tools_json, &conv);

// New ktxrs
KtxrsSamplerConfig sampler = {.top_k = 40, .top_p = 0.95, .temperature = 0.7, .seed = 42};
Ktxrs_Conversation_Create(engine, &sampler, "You are helpful", tools_json, false, &conv);
```

#### Sending Messages
```c
// Old API
LiteRtLmConversation_SendMessage(conv, "user", "Hello", &response);

// New ktxrs (blocking, compatible)
const char* msg_json = "{\"role\":\"user\",\"content\":\"Hello\"}";
Ktxrs_Conversation_SendMessage(conv, msg_json, &response_json);

// New ktxrs (streaming, NEW!)
KtxrsInputData inputs[] = {Ktxrs_MakeTextInput("Hello")};
Ktxrs_Session_GenerateContentStream(session, inputs, 1, my_callback, user_data);

// New ktxrs (async, NEW!)
Ktxrs_Conversation_SendMessageAsync(conv, msg_json, my_callback, user_data);
```

## Conclusion

### ✅ **NO Missing Capabilities**
All features from the old `rust_api` are preserved in ktxrs.

### 🚀 **Significant Enhancements**
ktxrs adds 14+ major new capabilities:
1. Session API for low-level control
2. Streaming generation
3. Async operations with callbacks
4. Multi-modal input (images, audio)
5. Sampler configuration
6. Multi-backend per modality
7. Cache control
8. Configurable token limits
9. Logging control
10. Process cancellation
11. Version information
12. Enhanced conversation API
13. NPU backend support
14. Benchmark-aware engine creation

### 📊 **API Surface**
- **Old API**: 11 functions
- **New ktxrs**: 25+ functions
- **Backward Compatibility**: Maintained through simple wrapper functions
