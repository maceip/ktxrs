// Copyright 2025 Kotlin-to-Rust API (ktxrs)
// Implementation of comprehensive C API for LiteRT-LM

#include "ktxrs.h"

#include <memory>
#include <string>
#include <cstring>
#include <thread>
#include <mutex>
#include <vector>
#include <variant>
#include <optional>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/base/log_severity.h"
#include "absl/log/absl_log.h"
#include "absl/log/globals.h"
#include "nlohmann/json.hpp"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/conversation/conversation.h"
#include "runtime/conversation/io_types.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/sampler_params.pb.h"
#include "litert/c/internal/litert_logging.h"
#include "tflite/minimal_logging.h"

using namespace litert::lm;

// ============================================================================
// Internal Helpers
// ============================================================================

namespace {

// Thread-local error message storage
thread_local std::string g_last_error;

void SetError(const std::string& error) {
  g_last_error = error;
}

KtxrsStatus StatusToKtxrs(const absl::Status& status) {
  if (status.ok()) {
    return KTXRS_OK;
  }
  SetError(std::string(status.message()));
  return KTXRS_ERROR;
}

// Convert backend enum
Backend ToLiteRtBackend(KtxrsBackend backend) {
  switch (backend) {
    case KTXRS_BACKEND_GPU:
      return Backend::GPU;
    case KTXRS_BACKEND_NPU:
      return Backend::NPU;
    default:
      return Backend::CPU;
  }
}

// Convert input data to LiteRT format
std::vector<InputData> ToLiteRtInputData(
    const KtxrsInputData* inputs, size_t num_inputs) {
  std::vector<InputData> result;
  result.reserve(num_inputs);

  for (size_t i = 0; i < num_inputs; ++i) {
    const auto& input = inputs[i];
    switch (input.type) {
      case KTXRS_INPUT_TEXT:
        result.emplace_back(InputText(input.text));
        break;
      case KTXRS_INPUT_IMAGE:
        result.emplace_back(InputImage(
            std::string(reinterpret_cast<const char*>(input.binary.data),
                       input.binary.size)));
        break;
      case KTXRS_INPUT_AUDIO:
        result.emplace_back(InputAudio(
            std::string(reinterpret_cast<const char*>(input.binary.data),
                       input.binary.size)));
        break;
    }
  }

  return result;
}

// Convert sampler config to protobuf
proto::SamplerParameters ToSamplerParams(const KtxrsSamplerConfig* config) {
  proto::SamplerParameters params;
  if (config) {
    params.set_type(proto::SamplerParameters::TOP_P);
    params.set_k(config->top_k);
    params.set_p(config->top_p);
    params.set_temperature(config->temperature);
    params.set_seed(config->seed);
  }
  return params;
}

// Wrapper for async callbacks to handle threading
struct AsyncCallbackContext {
  KtxrsMessageCallback callback;
  void* user_data;
  std::mutex mutex;
};

// Wrapper for streaming callbacks
struct StreamCallbackContext {
  KtxrsStreamCallback callback;
  void* user_data;
  std::mutex mutex;
};

}  // namespace

// ============================================================================
// Logging API
// ============================================================================

KtxrsStatus Ktxrs_SetMinLogSeverity(KtxrsLogSeverity severity) {
  absl::LogSeverityAtLeast absl_severity;
  LiteRtLogSeverity litert_severity;
  tflite::LogSeverity tflite_severity;

  switch (severity) {
    case KTXRS_LOG_VERBOSE:
    case KTXRS_LOG_DEBUG:
      absl_severity = absl::LogSeverityAtLeast::kInfo;
      litert_severity = kLiteRtLogSeverityVerbose;
      tflite_severity = tflite::TFLITE_LOG_VERBOSE;
      break;
    case KTXRS_LOG_INFO:
      absl_severity = absl::LogSeverityAtLeast::kInfo;
      litert_severity = kLiteRtLogSeverityInfo;
      tflite_severity = tflite::TFLITE_LOG_INFO;
      break;
    case KTXRS_LOG_WARNING:
      absl_severity = absl::LogSeverityAtLeast::kWarning;
      litert_severity = kLiteRtLogSeverityWarning;
      tflite_severity = tflite::TFLITE_LOG_WARNING;
      break;
    case KTXRS_LOG_ERROR:
      absl_severity = absl::LogSeverityAtLeast::kError;
      litert_severity = kLiteRtLogSeverityError;
      tflite_severity = tflite::TFLITE_LOG_ERROR;
      break;
    case KTXRS_LOG_FATAL:
      absl_severity = absl::LogSeverityAtLeast::kFatal;
      litert_severity = kLiteRtLogSeverityError;
      tflite_severity = tflite::TFLITE_LOG_ERROR;
      break;
    default:  // KTXRS_LOG_SILENT
      absl_severity = absl::LogSeverityAtLeast::kInfinity;
      litert_severity = kLiteRtLogSeveritySilent;
      tflite_severity = tflite::TFLITE_LOG_SILENT;
      break;
  }

  absl::SetMinLogLevel(absl_severity);
  LiteRtSetMinLoggerSeverity(LiteRtGetDefaultLogger(), litert_severity);
  tflite::logging_internal::MinimalLogger::SetMinimumLogSeverity(tflite_severity);

  return KTXRS_OK;
}

// ============================================================================
// Engine API
// ============================================================================

KtxrsStatus Ktxrs_Engine_CreateWithConfig(
    const KtxrsEngineConfig* config,
    KtxrsEnginePtr* out_engine) {

  if (!config || !out_engine) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    // Create model assets
    auto model_assets = ModelAssets::Create(config->model_path);
    if (!model_assets.ok()) {
      SetError("Failed to create model assets: " +
               std::string(model_assets.status().message()));
      return KTXRS_ERROR_MODEL_LOAD_FAILED;
    }

    // Convert backends
    Backend main_backend = ToLiteRtBackend(config->backend);
    std::optional<Backend> vision_backend = std::nullopt;
    std::optional<Backend> audio_backend = std::nullopt;

    if (config->vision_backend >= 0) {
      vision_backend = ToLiteRtBackend(config->vision_backend);
    }
    if (config->audio_backend >= 0) {
      audio_backend = ToLiteRtBackend(config->audio_backend);
    }

    // Create engine settings
    auto settings = EngineSettings::CreateDefault(
        *model_assets, main_backend, vision_backend, audio_backend);

    if (!settings.ok()) {
      SetError("Failed to create engine settings: " +
               std::string(settings.status().message()));
      return KTXRS_ERROR_MODEL_LOAD_FAILED;
    }

    // Configure cache directory
    if (config->cache_dir && strlen(config->cache_dir) > 0) {
      settings->GetMutableMainExecutorSettings().SetCacheDir(config->cache_dir);
      if (vision_backend.has_value()) {
        settings->GetMutableVisionExecutorSettings()->SetCacheDir(config->cache_dir);
      }
      if (audio_backend.has_value()) {
        settings->GetMutableAudioExecutorSettings()->SetCacheDir(config->cache_dir);
      }
    }

    // Configure max tokens
    if (config->max_num_tokens > 0) {
      settings->GetMutableMainExecutorSettings().SetMaxNumTokens(config->max_num_tokens);
    }

    // Enable benchmark if requested
    if (config->enable_benchmark) {
      settings->GetMutableBenchmarkParams();
    }

    // Create engine
    auto engine = Engine::CreateEngine(*settings);
    if (!engine.ok()) {
      SetError("Failed to create engine: " +
               std::string(engine.status().message()));
      return KTXRS_ERROR_MODEL_LOAD_FAILED;
    }

    *out_engine = engine->release();
    return KTXRS_OK;

  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Engine_Create(
    const char* model_path,
    KtxrsBackend backend,
    KtxrsEnginePtr* out_engine) {

  KtxrsEngineConfig config = {};
  config.model_path = model_path;
  config.backend = backend;
  config.vision_backend = static_cast<KtxrsBackend>(-1);
  config.audio_backend = static_cast<KtxrsBackend>(-1);
  config.max_num_tokens = 0;
  config.cache_dir = nullptr;
  config.enable_benchmark = false;

  return Ktxrs_Engine_CreateWithConfig(&config, out_engine);
}

void Ktxrs_Engine_Destroy(KtxrsEnginePtr engine) {
  if (engine) {
    delete static_cast<Engine*>(engine);
  }
}

// ============================================================================
// Session API
// ============================================================================

KtxrsStatus Ktxrs_Session_Create(
    KtxrsEnginePtr engine,
    const KtxrsSamplerConfig* sampler_config,
    KtxrsSessionPtr* out_session) {

  if (!engine || !out_session) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Engine* eng = static_cast<Engine*>(engine);

    // Create session config
    auto session_config = SessionConfig::CreateDefault();
    if (sampler_config) {
      session_config.GetMutableSamplerParams() = ToSamplerParams(sampler_config);
    }

    // Create session
    auto session = eng->CreateSession(session_config);
    if (!session.ok()) {
      SetError("Failed to create session: " +
               std::string(session.status().message()));
      return KTXRS_ERROR;
    }

    *out_session = session->release();
    return KTXRS_OK;

  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Session_RunPrefill(
    KtxrsSessionPtr session,
    const KtxrsInputData* inputs,
    size_t num_inputs) {

  if (!session || !inputs) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Engine::Session* sess = static_cast<Engine::Session*>(session);
    auto input_data = ToLiteRtInputData(inputs, num_inputs);

    auto status = sess->RunPrefill(input_data);
    if (!status.ok()) {
      SetError("Prefill failed: " + std::string(status.message()));
      return KTXRS_ERROR_GENERATION_FAILED;
    }

    return KTXRS_OK;

  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Session_RunDecode(
    KtxrsSessionPtr session,
    char** out_text) {

  if (!session || !out_text) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Engine::Session* sess = static_cast<Engine::Session*>(session);

    auto responses = sess->RunDecode();
    if (!responses.ok()) {
      SetError("Decode failed: " + std::string(responses.status().message()));
      return KTXRS_ERROR_GENERATION_FAILED;
    }

    if (responses->GetTexts().empty()) {
      *out_text = strdup("");
    } else {
      *out_text = strdup(responses->GetTexts()[0].c_str());
    }

    return KTXRS_OK;

  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Session_GenerateContent(
    KtxrsSessionPtr session,
    const KtxrsInputData* inputs,
    size_t num_inputs,
    char** out_text) {

  if (!session || !inputs || !out_text) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Engine::Session* sess = static_cast<Engine::Session*>(session);
    auto input_data = ToLiteRtInputData(inputs, num_inputs);

    auto responses = sess->GenerateContent(input_data);
    if (!responses.ok()) {
      SetError("Generation failed: " + std::string(responses.status().message()));
      return KTXRS_ERROR_GENERATION_FAILED;
    }

    if (responses->GetTexts().empty()) {
      *out_text = strdup("");
    } else {
      *out_text = strdup(responses->GetTexts()[0].c_str());
    }

    return KTXRS_OK;

  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Session_GenerateContentStream(
    KtxrsSessionPtr session,
    const KtxrsInputData* inputs,
    size_t num_inputs,
    KtxrsStreamCallback callback,
    void* user_data) {

  if (!session || !inputs || !callback) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Engine::Session* sess = static_cast<Engine::Session*>(session);
    auto input_data = ToLiteRtInputData(inputs, num_inputs);

    // Create callback wrapper
    auto stream_callback = [callback, user_data](absl::StatusOr<Responses> responses) {
      KtxrsResponse response = {};

      if (responses.ok()) {
        if (responses->GetTaskState() == TaskState::kDone) {
          response.state = KTXRS_TASK_DONE;
          response.text = nullptr;
          response.error_code = KTXRS_OK;
          response.error_message = nullptr;
        } else if (responses->GetTaskState() == TaskState::kMaxNumTokensReached) {
          response.state = KTXRS_TASK_MAX_TOKENS_REACHED;
          response.text = nullptr;
          response.error_code = KTXRS_OK;
          response.error_message = "Maximum tokens reached";
        } else {
          response.state = KTXRS_TASK_IN_PROGRESS;
          response.text = responses->GetTexts().empty() ? nullptr :
                          responses->GetTexts()[0].c_str();
          response.error_code = KTXRS_OK;
          response.error_message = nullptr;
        }
      } else {
        response.state = KTXRS_TASK_ERROR;
        response.text = nullptr;
        response.error_code = KTXRS_ERROR_GENERATION_FAILED;
        response.error_message = responses.status().message().data();
      }

      // Call user callback
      bool should_continue = callback(&response, user_data);
      (void)should_continue;  // TODO: use for cancellation
    };

    auto status = sess->GenerateContentStream(input_data, std::move(stream_callback));
    if (!status.ok()) {
      SetError("Stream failed: " + std::string(status.message()));
      return KTXRS_ERROR_GENERATION_FAILED;
    }

    return KTXRS_OK;

  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Session_CancelProcess(KtxrsSessionPtr session) {
  if (!session) {
    SetError("Invalid session");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Engine::Session* sess = static_cast<Engine::Session*>(session);
    sess->CancelProcess();
    return KTXRS_OK;
  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

void Ktxrs_Session_Destroy(KtxrsSessionPtr session) {
  if (session) {
    delete static_cast<Engine::Session*>(session);
  }
}

// ============================================================================
// Conversation API
// ============================================================================

KtxrsStatus Ktxrs_Conversation_Create(
    KtxrsEnginePtr engine,
    const KtxrsSamplerConfig* sampler_config,
    const char* system_instruction,
    const char* tools_json,
    bool disable_constraint_decoding,
    KtxrsConversationPtr* out_conversation) {

  if (!engine || !out_conversation) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Engine* eng = static_cast<Engine*>(engine);

    // Create session config
    auto session_config = SessionConfig::CreateDefault();
    if (sampler_config) {
      session_config.GetMutableSamplerParams() = ToSamplerParams(sampler_config);
    }

    // Build preface
    std::optional<Preface> preface = std::nullopt;
    if ((system_instruction && strlen(system_instruction) > 0) ||
        (tools_json && strlen(tools_json) > 0)) {

      JsonPreface json_preface;

      // Add system instruction
      if (system_instruction && strlen(system_instruction) > 0) {
        json_preface.messages = {
          JsonMessage{
            {"role", "system"},
            {"content", system_instruction}
          }
        };
      }

      // Add tools
      if (tools_json && strlen(tools_json) > 0) {
        try {
          json_preface.tools = nlohmann::ordered_json::parse(tools_json);
        } catch (const nlohmann::json::exception& e) {
          SetError(std::string("Failed to parse tools JSON: ") + e.what());
          return KTXRS_ERROR_INVALID_ARGS;
        }
      }

      preface = json_preface;
    }

    // Create conversation config
    auto config = ConversationConfig::CreateFromSessionConfig(
        *eng, session_config, preface, std::nullopt);

    if (!config.ok()) {
      SetError("Failed to create conversation config: " +
               std::string(config.status().message()));
      return KTXRS_ERROR;
    }

    // Create conversation
    auto conversation = Conversation::Create(*eng, *config);
    if (!conversation.ok()) {
      SetError("Failed to create conversation: " +
               std::string(conversation.status().message()));
      return KTXRS_ERROR;
    }

    *out_conversation = conversation->release();
    return KTXRS_OK;

  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Conversation_SendMessage(
    KtxrsConversationPtr conversation,
    const char* message_json,
    char** out_response_json) {

  if (!conversation || !message_json || !out_response_json) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Conversation* conv = static_cast<Conversation*>(conversation);

    // Parse message
    JsonMessage message = nlohmann::ordered_json::parse(message_json);

    // Send message
    auto response = conv->SendMessage(message);
    if (!response.ok()) {
      SetError("Send message failed: " + std::string(response.status().message()));
      return KTXRS_ERROR_GENERATION_FAILED;
    }

    // Convert response to JSON
    if (!std::holds_alternative<JsonMessage>(*response)) {
      SetError("Response is not a JsonMessage");
      return KTXRS_ERROR;
    }

    auto json_response = std::get<JsonMessage>(*response);
    *out_response_json = strdup(json_response.dump().c_str());

    return KTXRS_OK;

  } catch (const nlohmann::json::exception& e) {
    SetError(std::string("JSON error: ") + e.what());
    return KTXRS_ERROR_INVALID_ARGS;
  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Conversation_SendMessageAsync(
    KtxrsConversationPtr conversation,
    const char* message_json,
    KtxrsMessageCallback callback,
    void* user_data) {

  if (!conversation || !message_json || !callback) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Conversation* conv = static_cast<Conversation*>(conversation);

    // Parse message
    JsonMessage message = nlohmann::ordered_json::parse(message_json);

    // Create callback wrapper
    auto async_callback = [callback, user_data](absl::StatusOr<Message> message) {
      KtxrsResponse response = {};

      if (message.ok()) {
        if (!std::holds_alternative<JsonMessage>(*message)) {
          response.state = KTXRS_TASK_ERROR;
          response.error_code = KTXRS_ERROR;
          response.error_message = "Not a JsonMessage";
          response.text = nullptr;
        } else {
          auto json_message = std::get<JsonMessage>(*message);
          if (json_message.is_null()) {
            response.state = KTXRS_TASK_DONE;
            response.text = nullptr;
            response.error_code = KTXRS_OK;
            response.error_message = nullptr;
          } else {
            response.state = KTXRS_TASK_IN_PROGRESS;
            std::string msg_str = json_message.dump();
            response.text = msg_str.c_str();
            response.error_code = KTXRS_OK;
            response.error_message = nullptr;
          }
        }
      } else {
        response.state = KTXRS_TASK_ERROR;
        response.text = nullptr;
        response.error_code = KTXRS_ERROR_GENERATION_FAILED;
        response.error_message = message.status().message().data();
      }

      callback(&response, user_data);
    };

    auto status = conv->SendMessageAsync(message, std::move(async_callback));
    if (!status.ok()) {
      SetError("Async send failed: " + std::string(status.message()));
      return KTXRS_ERROR_GENERATION_FAILED;
    }

    return KTXRS_OK;

  } catch (const nlohmann::json::exception& e) {
    SetError(std::string("JSON error: ") + e.what());
    return KTXRS_ERROR_INVALID_ARGS;
  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Conversation_CancelProcess(KtxrsConversationPtr conversation) {
  if (!conversation) {
    SetError("Invalid conversation");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Conversation* conv = static_cast<Conversation*>(conversation);
    conv->CancelProcess();
    return KTXRS_OK;
  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

KtxrsStatus Ktxrs_Conversation_GetBenchmarkInfo(
    KtxrsConversationPtr conversation,
    KtxrsBenchmarkInfo** out_benchmark) {

  if (!conversation || !out_benchmark) {
    SetError("Invalid arguments");
    return KTXRS_ERROR_INVALID_ARGS;
  }

  try {
    Conversation* conv = static_cast<Conversation*>(conversation);

    auto benchmark_result = conv->GetBenchmarkInfo();
    if (!benchmark_result.ok()) {
      SetError("Failed to get benchmark: " +
               std::string(benchmark_result.status().message()));
      return KTXRS_ERROR;
    }

    const BenchmarkInfo& benchmark = *benchmark_result;

    auto* info = new KtxrsBenchmarkInfo();
    memset(info, 0, sizeof(KtxrsBenchmarkInfo));

    // Prefill data
    info->total_prefill_turns = benchmark.GetTotalPrefillTurns();
    if (info->total_prefill_turns > 0) {
      info->prefill_turns = new KtxrsTurnBenchmark[info->total_prefill_turns];
      for (uint32_t i = 0; i < info->total_prefill_turns; i++) {
        const auto& turn = benchmark.GetPrefillTurn(i);
        info->prefill_turns[i].num_tokens = turn.num_tokens;
        info->prefill_turns[i].duration_seconds = absl::ToDoubleSeconds(turn.duration);
        info->prefill_turns[i].tokens_per_sec = benchmark.GetPrefillTokensPerSec(i);
      }
      info->last_prefill_token_count =
          benchmark.GetPrefillTurn(info->total_prefill_turns - 1).num_tokens;
    }

    // Decode data
    info->total_decode_turns = benchmark.GetTotalDecodeTurns();
    if (info->total_decode_turns > 0) {
      info->decode_turns = new KtxrsTurnBenchmark[info->total_decode_turns];
      for (uint32_t i = 0; i < info->total_decode_turns; i++) {
        const auto& turn = benchmark.GetDecodeTurn(i);
        info->decode_turns[i].num_tokens = turn.num_tokens;
        info->decode_turns[i].duration_seconds = absl::ToDoubleSeconds(turn.duration);
        info->decode_turns[i].tokens_per_sec = benchmark.GetDecodeTokensPerSec(i);
      }
      info->last_decode_token_count =
          benchmark.GetDecodeTurn(info->total_decode_turns - 1).num_tokens;
    }

    // TTFT
    info->time_to_first_token_ms = benchmark.GetTimeToFirstToken() * 1000.0;

    *out_benchmark = info;
    return KTXRS_OK;

  } catch (const std::exception& e) {
    SetError(std::string("Exception: ") + e.what());
    return KTXRS_ERROR;
  }
}

void Ktxrs_Conversation_Destroy(KtxrsConversationPtr conversation) {
  if (conversation) {
    delete static_cast<Conversation*>(conversation);
  }
}

// ============================================================================
// Benchmark API
// ============================================================================

void Ktxrs_FreeBenchmark(KtxrsBenchmarkInfo* benchmark) {
  if (benchmark) {
    delete[] benchmark->prefill_turns;
    delete[] benchmark->decode_turns;
    delete benchmark;
  }
}

// ============================================================================
// Utility Functions
// ============================================================================

void Ktxrs_FreeString(char* str) {
  if (str) {
    free(str);
  }
}

const char* Ktxrs_GetLastError() {
  return g_last_error.c_str();
}

const char* Ktxrs_GetVersion() {
  return "ktxrs-1.0.0";
}
