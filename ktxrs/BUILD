# Copyright 2025 ktxrs (Kotlin-to-Rust API)
# Comprehensive C API for LiteRT-LM combining all features

cc_library(
    name = "ktxrs_lib",
    srcs = ["ktxrs.cc"],
    hdrs = ["ktxrs.h"],
    deps = [
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@nlohmann_json//:json",
        "@litert//litert/c/internal:litert_logging",
        "//runtime/conversation",
        "//runtime/conversation:io_types",
        "//runtime/engine:engine_interface",
        "//runtime/engine:engine_settings",
        "//runtime/engine:io_types",
        "//runtime/executor:executor_settings_base",
        "//runtime/proto:sampler_params_cc_proto",
        "@litert//tflite:minimal_logging",
    ],
    visibility = ["//visibility:public"],
)

cc_binary(
    name = "ktxrs.so",
    srcs = [
        "ktxrs.cc",
        "ktxrs.h",
    ],
    deps = [
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@nlohmann_json//:json",
        "@litert//litert/c/internal:litert_logging",
        "//runtime/conversation",
        "//runtime/conversation:io_types",
        "//runtime/engine:engine_interface",
        "//runtime/engine:engine_settings",
        "//runtime/engine:io_types",
        "//runtime/executor:executor_settings_base",
        "//runtime/proto:sampler_params_cc_proto",
        "@litert//tflite:minimal_logging",
    ],
    linkshared = 1,
    linkopts = select({
        "@platforms//os:macos": [
            "-Wl,-install_name,@rpath/ktxrs.dylib",
        ],
        "//conditions:default": [
            "-Wl,-soname,ktxrs.so",
        ],
    }),
    visibility = ["//visibility:public"],
)

# On macOS, create a .dylib symlink/copy
genrule(
    name = "ktxrs_dylib",
    srcs = [":ktxrs.so"],
    outs = ["ktxrs.dylib"],
    cmd = "cp $< $@",
    visibility = ["//visibility:public"],
)
