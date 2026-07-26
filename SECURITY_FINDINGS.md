# Security Vulnerability Findings — `runtime/components/`

Report generated from manual source code review of `runtime/components/` and directly-called utility code in `runtime/util/`.

---

## Finding 1: Integer Overflow in Tensor Buffer Allocation

**Severity:** HIGH  
**Location:** `runtime/util/convert_tensor_buffer.h:70-79`  
**Title:** Integer overflow in `CreateTensorBuffer` size calculation leads to heap overflow

### Description

The `CreateTensorBuffer<T>()` template function computes the total number of tensor elements by multiplying all dimension values together using a 32-bit `int` accumulator. When attacker-controlled model metadata specifies large tensor dimensions whose product exceeds `INT32_MAX` (~2.1 billion), the multiplication silently wraps around. The subsequent `size * sizeof(T)` multiplication also overflows. The result is an undersized heap allocation passed to `TensorBuffer::CreateManaged`. Any subsequent write into this buffer (based on the tensor's declared logical dimensions) corrupts adjacent heap memory.

### Impact

Heap buffer overflow. An attacker who controls a model file can craft tensor dimensions that overflow the 32-bit size calculation, causing allocation of a buffer that is far too small. When tensor data is later copied into this buffer, it corrupts the heap, potentially enabling arbitrary code execution.

### Attack Path

1. Attacker crafts a malicious `.litertlm` or `.task` model file with a tensor whose dimensions multiply to more than `INT32_MAX` (e.g., `{65536, 65536}`).
2. Victim loads the model via `ModelResourcesLitertLm::Create` or `ModelResourcesTask::Create`.
3. During inference, `CreateTensorBuffer` is called — the `int size` variable overflows (e.g., `65536 * 65536 = 0` as `int32`).
4. A buffer of 0 (or very small) bytes is allocated.
5. Downstream code writes tensor data based on the logical dimensions, overflowing the heap buffer.

### Evidence

```
runtime/util/convert_tensor_buffer.h:70-79

  int size = 1;
  for (int dim : dimensions) {
    size *= dim;          // <-- int32 overflow when product exceeds INT32_MAX
  }
  return ::litert::TensorBuffer::CreateManaged(
      buffer_type,
      ::litert::RankedTensorType(ElementTypeFor<T>::kType,
                                 ::litert::Layout(std::move(dimensions))),
      size * sizeof(T));  // <-- also overflows
```

The function is called from multiple code paths including `Tokenizer::TokenIdsToTensorBuffer` (tokenizer.h:59-65) and indirectly from all components that create tensor buffers.

### Remediation

- Use `size_t` (64-bit unsigned) instead of `int` for the size accumulator.
- Add overflow-checked multiplication (e.g., `__builtin_mul_overflow` or `absl::CheckedMul`) before each `size *= dim` and before `size * sizeof(T)`.
- Return an error status if overflow is detected.

---

## Finding 2: Integer Overflow in `DropTokensfromTensorBuffer` Causes Heap Corruption

**Severity:** HIGH  
**Location:** `runtime/util/convert_tensor_buffer.h:249-301`  
**Title:** Multiple integer overflows in dimension product and offset calculations enable out-of-bounds `memcpy`/`memset`

### Description

`DropTokensfromTensorBuffer` computes three products of dimension sizes (`prev_dims_size`, `target_dims_size`, `next_dims_size`) as `int`, then uses these in offset arithmetic (`i * next_dims_size * target_dims_size + j * next_dims_size`) for `memcpy` and `memset` calls. If any dimension product overflows `int32`, the computed offsets are incorrect. Since the tensor buffer itself may also be undersized (due to Finding 1), the `memcpy` and `memset` operations write to incorrect heap locations.

### Impact

Heap corruption via out-of-bounds write. The overflowed offset can cause `memcpy` to read from and write to addresses far outside the allocated tensor buffer, enabling an attacker to corrupt arbitrary heap data.

### Attack Path

1. Attacker provides a malicious model with tensor dimensions like `[2, 100, 100000000]`.
2. `CreateTensorBuffer` allocates an undersized buffer due to overflow (Finding 1).
3. During inference, `DropTokensfromTensorBuffer` is called on this tensor for KV-cache management.
4. The `prev_dims_size` and `next_dims_size` products overflow, producing small or negative offsets.
5. `memcpy(target_ptr + dst_offset, target_ptr + src_offset, ...)` writes to an arbitrary location relative to the buffer, corrupting the heap.

### Evidence

```
runtime/util/convert_tensor_buffer.h:249-256

  int prev_dims_size = 1;
  for (int i = 0; i < dimension; ++i) {
    prev_dims_size *= dimensions[i];   // int32 overflow
  }
  int target_dims_size = dimensions[dimension];
  int next_dims_size = 1;
  for (int i = dimension + 1; i < dimensions.size(); ++i) {
    next_dims_size *= dimensions[i];   // int32 overflow
  }

runtime/util/convert_tensor_buffer.h:286-290

  int dst_offset =
      i * next_dims_size * target_dims_size + j * next_dims_size;  // overflow
  int src_offset = i * next_dims_size * target_dims_size +
                 (j + num_tokens_to_drop) * next_dims_size;        // overflow
  std::memcpy(target_ptr + dst_offset, target_ptr + src_offset,
              next_dims_size * sizeof(T));                         // corrupt size
```

### Remediation

- Use `size_t` for all dimension product and offset computations.
- Add checked arithmetic and validate that all offsets are within the buffer's `PackedSize()` before performing `memcpy`/`memset`.

---

## Finding 3: Division by Zero in Mel Filterbank Inverse Transform

**Severity:** MEDIUM  
**Location:** `runtime/components/preprocessor/mel_filterbank.cc:206-219`  
**Title:** `channel_weights_sum_` can be zero, causing floating-point division by zero in `ToSquaredMagnitudeFft`

### Description

During `MelFilterbank::Initialize`, if too many mel channels are requested relative to the FFT size, some channels receive zero total FFT bin weight. The `Initialize` method only logs a warning for channels with weight sum below 0.5 — it does not reject configurations where the sum is exactly 0.0, and does not return an error. When `ToSquaredMagnitudeFft` is subsequently called, it divides by `channel_weights_sum_[channel]`, producing `inf` or `NaN` values. These propagate through downstream audio preprocessing and model inference.

### Impact

Denial of service. A crafted model configuration can cause the audio preprocessing pipeline to produce NaN/inf values, which propagate through the model, causing garbage output or triggering assertion failures in downstream components. The model continues to consume CPU/GPU resources while producing no useful output.

### Attack Path

1. Attacker provides a malicious model with audio preprocessing config specifying `mel_channel_count = 500` but `fft_length = 64` (too many channels for the FFT resolution).
2. `MelFilterbank::Initialize` succeeds — it only warns about low-weight channels, but does not fail.
3. Several `channel_weights_sum_[c]` values are exactly 0.0.
4. `ToSquaredMagnitudeFft` divides by zero: `weights_[i] * mel[channel] / channel_weights_sum_[channel]` → `inf`.
5. `inf` values propagate to the audio encoder model, corrupting all subsequent inference.

### Evidence

```
runtime/components/preprocessor/mel_filterbank.cc:127-147  (Initialize — warning only)

  std::vector<int> bad_channels;
  for (int c = 0; c < num_mel_channels_; ++c) {
    if (channel_weights_sum_[c] < 0.5) {
      bad_channels.push_back(c);
    }
  }
  if (!bad_channels.empty()) {
    ABSL_LOG(WARNING) << "Missing " << bad_channels.size() << " bands ...";
  }                                     // <-- no error returned

runtime/components/preprocessor/mel_filterbank.cc:212-215  (ToSquaredMagnitudeFft — divide by zero)

  if (channel >= 0) {
    (*squared_magnitude_fft)[i] +=
        weights_[i] * mel[channel] / channel_weights_sum_[channel];
                                        // ^^ division by zero when sum is 0.0
  }
```

### Remediation

- In `Initialize`, return `absl::InvalidArgumentError` if any `channel_weights_sum_[c]` is below a safe threshold (e.g., `< epsilon`), rather than just logging a warning.
- Alternatively, in `ToSquaredMagnitudeFft`, check for zero denominators and skip the contribution or clamp to zero.

---

## Finding 4: Out-of-Bounds Vector Access in `FakeConstraint::ComputeBitmap`

**Severity:** LOW (test/debug code, but pattern could be copied)  
**Location:** `runtime/components/constrained_decoding/fake_constraint.cc:61-66`  
**Title:** Missing bounds check before vector index access in `ComputeBitmap`

### Description

`FakeConstraint::ComputeBitmap` accesses `token_ids_[fake_state.index()]` without first checking that `fake_state.index() < token_ids_.size()`. While `ComputeNext` does validate bounds (line 54), `ComputeBitmap` does not. If `ComputeBitmap` is called when the constraint is in an ended state (index == token_ids_.size()), this is an out-of-bounds vector read. The `ConstrainedDecoder` usage pattern prevents this in practice (it resets ended states before masking), but the missing check makes the code fragile and unsafe if the calling contract changes.

### Impact

Out-of-bounds heap read. In the current usage pattern through `ConstrainedDecoder`, this is not reachable. However, if `ComputeBitmap` is called directly with an ended state (e.g., by a different caller or due to a logic change), it reads past the vector boundary, potentially leaking heap data or causing a crash.

### Attack Path

1. A caller invokes `ComputeBitmap` on a `FakeConstraint` that is in an ended state (index == token_ids_.size()).
2. `token_ids_[fake_state.index()]` reads past the end of the vector.
3. The garbage value is used as a token ID for the `SingleAllowedTokenBitmap`, causing incorrect constraint behavior.

### Evidence

```
runtime/components/constrained_decoding/fake_constraint.cc:61-66

  absl::StatusOr<std::unique_ptr<Bitmap>> FakeConstraint::ComputeBitmap(
      const State& state) const {
    const auto& fake_state = static_cast<const FakeState&>(state);
    return std::make_unique<SingleAllowedTokenBitmap>(
        token_ids_[fake_state.index()]);     // <-- no bounds check
  }

Compare with ComputeNext (same file, line 53-54):
  if (fake_state.index() >= token_ids_.size()) {
    return absl::InvalidArgumentError("Invalid state");  // <-- has bounds check
  }
```

### Remediation

- Add the same bounds check as `ComputeNext`: return `absl::InvalidArgumentError` if `fake_state.index() >= token_ids_.size()`.

---

## Finding 5: Unset Sampled Token ID in Floating-Point Edge Case

**Severity:** LOW  
**Location:** `runtime/components/sampling_cpu_util.cc:246-253`  
**Title:** `TopKTopPSampling` may fail to assign a sampled token due to floating-point rounding, defaulting to token ID 0

### Description

In the `TopKTopPSampling` function, after computing `cumulative_prob` in a forward pass and drawing `random_sample` from `[0, cumulative_prob)`, the code re-accumulates probabilities in sorted order to find which token the random sample falls into. Due to IEEE 754 floating-point non-associativity, the re-accumulated `current_cumulative` may be slightly less than `cumulative_prob`, even after all iterations. If `random_sample` falls in this gap (extremely unlikely but possible), no token is selected, and `sampled_ids[b]` remains at its default value of 0 (from `resize`).

### Impact

Token ID 0 (typically a special token like BOS or PAD) is returned as the sampled token. This causes incorrect model output. In scoring code, `sampled_scores[b]` also remains 0.0, and `log(0.0) = -inf` propagates through log-likelihood calculations.

### Attack Path

1. Legitimate inference with specific logit distributions that cause floating-point rounding in the cumulative probability sum.
2. `random_sample` is drawn very close to `cumulative_prob`.
3. The re-accumulation loop fails to reach `random_sample` due to floating-point precision.
4. `sampled_ids[b]` is not set (remains 0), `sampled_scores[b]` remains 0.0.
5. Token 0 is emitted; downstream `log(0.0)` produces `-inf` in scoring.

### Evidence

```
runtime/components/sampling_cpu_util.cc:216-228  (first accumulation)

  for (int i = 0; i < k; ++i) {
    cumulative_prob += (*probabilities)[b * k + index_of_topk[i]];
    ...
  }

runtime/components/sampling_cpu_util.cc:243-253  (second accumulation, different order possible)

  std::uniform_real_distribution<double> dist(0.0, cumulative_prob);
  double random_sample = dist(rng);
  double current_cumulative = 0.0;
  for (int i = 0; i < final_sample_size; ++i) {
    current_cumulative += (*probabilities)[b * k + index_of_topk[i]];
    if (random_sample <= current_cumulative) {
      sampled_ids[b] = (*topk_token_ids)[b * k + index_of_topk[i]];
      sampled_scores[b] = (*probabilities)[b * k + index_of_topk[i]];
      break;
    }
  }
  // If loop completes without break, sampled_ids[b] == 0 (default)
```

### Remediation

- After the sampling loop, if no token was selected (loop ran to completion without break), fall back to selecting the highest-probability token (`index_of_topk[0]`).
- Alternatively, use `>=` instead of `<=` for the last iteration, or set a fallback after the loop.

---

## Finding 6: Unchecked `int` Cast of `size_t` in `TokenIdsToTensorBuffer`

**Severity:** MEDIUM  
**Location:** `runtime/components/tokenizer.h:59-65`  
**Title:** `static_cast<int>(token_ids.size())` truncates large token counts, causing dimension mismatch

### Description

`Tokenizer::TokenIdsToTensorBuffer` casts `token_ids.size()` (a `size_t`, typically 64-bit) to `int` (32-bit signed) for the tensor dimension. If the token ID vector exceeds `INT32_MAX` elements (e.g., from processing a very large document), the cast truncates or wraps the value. The resulting tensor dimension is incorrect — it may be negative or a small positive number — while the actual data buffer (sized from the span) is correctly large. This dimension/data mismatch causes downstream code to misinterpret the tensor shape.

### Impact

If `token_ids.size() > INT32_MAX`, the dimension wraps (e.g., to a negative value or small positive). Downstream code relying on the tensor's declared dimensions could compute incorrect offsets, leading to out-of-bounds access. On most systems, accumulating 2+ billion tokens requires ~8 GB of RAM, making this unlikely but feasible on large-memory servers processing long contexts.

### Attack Path

1. An application tokenizes a very large input (e.g., concatenation of many documents) producing >2^31 tokens.
2. `TokenIdsToTensorBuffer` casts `token_ids.size()` to `int`, producing a wrapped value.
3. The tensor's declared shape `{1, wrapped_value}` does not match the actual buffer size.
4. Downstream tensor operations read/write based on the incorrect dimension, causing out-of-bounds memory access.

### Evidence

```
runtime/components/tokenizer.h:59-65

  absl::StatusOr<TensorBuffer> TokenIdsToTensorBuffer(
      const TokenIds& token_ids) {
    LITERT_ASSIGN_OR_RETURN(
        auto tensor,
        CopyToTensorBuffer<int>(absl::MakeConstSpan(token_ids),
                                {1, static_cast<int>(token_ids.size())}));
                                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                                    Truncates size_t to int32
    return tensor;
  }
```

### Remediation

- Validate that `token_ids.size() <= INT32_MAX` before the cast, and return an error if exceeded.
- Consider using a wider type for dimensions throughout the tensor infrastructure.
