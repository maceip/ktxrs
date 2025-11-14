// Copyright 2025 Kotlin-to-Rust API (ktxrs)
// Comprehensive C API for LiteRT-LM combining Kotlin JNI and Rust API features
//
// This API provides:
// - Streaming generation with callbacks
// - Async messaging with callbacks
// - Multi-modal input (text + images + audio)
// - Sampler configuration (top_k, top_p, temperature, seed)
// - Session-based architecture (prefill/decode separation)
// - Process cancellation
// - Multi-backend support (main + vision + audio)
// - Logging control
// - Platform-specific optimizations

#ifndef KTXRS_H_
#define KTXRS_H_

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Types and Enums
// ============================================================================

// Opaque pointers
typedef void* KtxrsEnginePtr;
typedef void* KtxrsSessionPtr;
typedef void* KtxrsConversationPtr;

// Backend types
typedef enum {
  KTXRS_BACKEND_CPU = 0,
  KTXRS_BACKEND_GPU = 1,
  KTXRS_BACKEND_NPU = 2,
} KtxrsBackend;

// Status codes
typedef enum {
  KTXRS_OK = 0,
  KTXRS_ERROR = 1,
  KTXRS_ERROR_INVALID_ARGS = 2,
  KTXRS_ERROR_MODEL_LOAD_FAILED = 3,
  KTXRS_ERROR_GENERATION_FAILED = 4,
  KTXRS_ERROR_CANCELLED = 5,
} KtxrsStatus;

// Log severity levels
typedef enum {
  KTXRS_LOG_VERBOSE = 0,
  KTXRS_LOG_DEBUG = 1,
  KTXRS_LOG_INFO = 2,
  KTXRS_LOG_WARNING = 3,
  KTXRS_LOG_ERROR = 4,
  KTXRS_LOG_FATAL = 5,
  KTXRS_LOG_SILENT = 6,
} KtxrsLogSeverity;

// Input data types for multi-modal support
typedef enum {
  KTXRS_INPUT_TEXT = 0,
  KTXRS_INPUT_IMAGE = 1,
  KTXRS_INPUT_AUDIO = 2,
} KtxrsInputType;

// Input data structure
typedef struct {
  KtxrsInputType type;
  union {
    const char* text;
    struct {
      const uint8_t* data;
      size_t size;
    } binary;
  };
} KtxrsInputData;

// Sampler configuration
typedef struct {
  int32_t top_k;
  double top_p;
  double temperature;
  int32_t seed;
} KtxrsSamplerConfig;

// Engine configuration
typedef struct {
  const char* model_path;
  KtxrsBackend backend;
  KtxrsBackend vision_backend;  // -1 for none
  KtxrsBackend audio_backend;   // -1 for none
  int32_t max_num_tokens;        // 0 for default
  const char* cache_dir;         // NULL for no cache
  bool enable_benchmark;
} KtxrsEngineConfig;

// Benchmark info per turn
typedef struct {
  int32_t num_tokens;
  double duration_seconds;
  double tokens_per_sec;
} KtxrsTurnBenchmark;

// Complete benchmark information
typedef struct {
  uint32_t total_prefill_turns;
  KtxrsTurnBenchmark* prefill_turns;
  uint32_t total_decode_turns;
  KtxrsTurnBenchmark* decode_turns;
  double time_to_first_token_ms;
  int32_t last_prefill_token_count;
  int32_t last_decode_token_count;
} KtxrsBenchmarkInfo;

// Task state for streaming
typedef enum {
  KTXRS_TASK_IN_PROGRESS = 0,
  KTXRS_TASK_DONE = 1,
  KTXRS_TASK_MAX_TOKENS_REACHED = 2,
  KTXRS_TASK_ERROR = 3,
} KtxrsTaskState;

// Response from streaming/async operations
typedef struct {
  KtxrsTaskState state;
  const char* text;  // NULL if not applicable
  KtxrsStatus error_code;
  const char* error_message;  // NULL if no error
} KtxrsResponse;

// ============================================================================
// Callback Types
// ============================================================================

// Streaming callback: called for each token/chunk
// Return false to cancel the stream
typedef bool (*KtxrsStreamCallback)(const KtxrsResponse* response, void* user_data);

// Async message callback
typedef void (*KtxrsMessageCallback)(const KtxrsResponse* response, void* user_data);

// ============================================================================
// Logging API
// ============================================================================

// Set minimum log severity for all logging frameworks
KtxrsStatus Ktxrs_SetMinLogSeverity(KtxrsLogSeverity severity);

// ============================================================================
// Engine API
// ============================================================================

// Create engine with full configuration
KtxrsStatus Ktxrs_Engine_CreateWithConfig(
    const KtxrsEngineConfig* config,
    KtxrsEnginePtr* out_engine);

// Create engine with simple configuration (backward compatible)
KtxrsStatus Ktxrs_Engine_Create(
    const char* model_path,
    KtxrsBackend backend,
    KtxrsEnginePtr* out_engine);

// Destroy engine
void Ktxrs_Engine_Destroy(KtxrsEnginePtr engine);

// ============================================================================
// Session API (Fine-grained control)
// ============================================================================

// Create session with optional sampler config
KtxrsStatus Ktxrs_Session_Create(
    KtxrsEnginePtr engine,
    const KtxrsSamplerConfig* sampler_config,  // NULL for default
    KtxrsSessionPtr* out_session);

// Run prefill phase
KtxrsStatus Ktxrs_Session_RunPrefill(
    KtxrsSessionPtr session,
    const KtxrsInputData* inputs,
    size_t num_inputs);

// Run decode phase (single step)
KtxrsStatus Ktxrs_Session_RunDecode(
    KtxrsSessionPtr session,
    char** out_text);

// Generate content (blocking, combines prefill + decode)
KtxrsStatus Ktxrs_Session_GenerateContent(
    KtxrsSessionPtr session,
    const KtxrsInputData* inputs,
    size_t num_inputs,
    char** out_text);

// Generate content with streaming callback
KtxrsStatus Ktxrs_Session_GenerateContentStream(
    KtxrsSessionPtr session,
    const KtxrsInputData* inputs,
    size_t num_inputs,
    KtxrsStreamCallback callback,
    void* user_data);

// Cancel ongoing generation
KtxrsStatus Ktxrs_Session_CancelProcess(KtxrsSessionPtr session);

// Destroy session
void Ktxrs_Session_Destroy(KtxrsSessionPtr session);

// ============================================================================
// Conversation API (High-level, stateful)
// ============================================================================

// Create conversation with optional system instruction and tools
KtxrsStatus Ktxrs_Conversation_Create(
    KtxrsEnginePtr engine,
    const KtxrsSamplerConfig* sampler_config,  // NULL for default
    const char* system_instruction,             // NULL for none
    const char* tools_json,                     // NULL for none
    bool disable_constraint_decoding,
    KtxrsConversationPtr* out_conversation);

// Send message synchronously (blocking)
KtxrsStatus Ktxrs_Conversation_SendMessage(
    KtxrsConversationPtr conversation,
    const char* message_json,
    char** out_response_json);

// Send message asynchronously with callback
KtxrsStatus Ktxrs_Conversation_SendMessageAsync(
    KtxrsConversationPtr conversation,
    const char* message_json,
    KtxrsMessageCallback callback,
    void* user_data);

// Cancel ongoing conversation process
KtxrsStatus Ktxrs_Conversation_CancelProcess(KtxrsConversationPtr conversation);

// Get benchmark info for conversation
KtxrsStatus Ktxrs_Conversation_GetBenchmarkInfo(
    KtxrsConversationPtr conversation,
    KtxrsBenchmarkInfo** out_benchmark);

// Destroy conversation
void Ktxrs_Conversation_Destroy(KtxrsConversationPtr conversation);

// ============================================================================
// Benchmark API
// ============================================================================

// Free benchmark info structure
void Ktxrs_FreeBenchmark(KtxrsBenchmarkInfo* benchmark);

// ============================================================================
// Utility Functions
// ============================================================================

// Free string allocated by the library
void Ktxrs_FreeString(char* str);

// Get last error message (thread-local)
const char* Ktxrs_GetLastError();

// Get version string
const char* Ktxrs_GetVersion();

// ============================================================================
// Helper Functions for Multi-modal Input
// ============================================================================

// Create text input (does not copy, user must keep text alive)
static inline KtxrsInputData Ktxrs_MakeTextInput(const char* text) {
  KtxrsInputData input;
  input.type = KTXRS_INPUT_TEXT;
  input.text = text;
  return input;
}

// Create image input (does not copy, user must keep data alive)
static inline KtxrsInputData Ktxrs_MakeImageInput(const uint8_t* data, size_t size) {
  KtxrsInputData input;
  input.type = KTXRS_INPUT_IMAGE;
  input.binary.data = data;
  input.binary.size = size;
  return input;
}

// Create audio input (does not copy, user must keep data alive)
static inline KtxrsInputData Ktxrs_MakeAudioInput(const uint8_t* data, size_t size) {
  KtxrsInputData input;
  input.type = KTXRS_INPUT_AUDIO;
  input.binary.data = data;
  input.binary.size = size;
  return input;
}

#ifdef __cplusplus
}
#endif

#endif  // KTXRS_H_
