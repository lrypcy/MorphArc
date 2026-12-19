// FP32 token-step ABI. Matrix rows are output features, as in HF checkpoints.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif
using I = int64_t;
// Debug builds expose synchronous views while each scratch value is live.
#ifdef MORPHARC_TRACE
using Observer = void (*)(I, const char *, const float *, I);
static thread_local Observer observer = nullptr;
static thread_local I currentLayer = -1;
extern "C" void arc_observe(Observer fn) { observer = fn; }
static void observe(I layer, const char *name, const float *x, I count) {
  if (observer)
    observer(layer, name, x, count);
}
#else
#define observe(...) ((void)0)
#endif

static void project(float *y, const float *w, const float *x, I rows, I cols,
                    float beta = 0) {
#ifdef __APPLE__
  cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1, w, cols, x, 1, beta,
              y, 1);
#else
  for (I i = 0; i < rows; i++) {
    float v = beta ? y[i] : 0;
    for (I j = 0; j < cols; j++)
      v += w[i * cols + j] * x[j];
    y[i] = v;
  }
#endif
}
static void norm(float *y, const float *x, const float *w, I n, float eps) {
  float sum = 0;
  for (I j = 0; j < n; j++)
    sum += x[j] * x[j];
  float inv = 1.f / std::sqrt(sum / n + eps);
  for (I j = 0; j < n; j++)
    y[j] = x[j] * inv * w[j];
}
static void rotate(float *x, I n, I d, I pos, float base) {
  for (I j = 0; j < d / 2; j++) {
    float angle = pos * std::pow(base, -2.f * j / d);
    float c = std::cos(angle), s = std::sin(angle);
    for (I p = j; p < n; p += d) {
      float u = x[p], v = x[p + d / 2];
      x[p] = u * c - v * s;
      x[p + d / 2] = v * c + u * s;
    }
  }
}
extern "C" void arc_embed(float *x, const float *w, I offset, I token, I h) {
  std::copy_n(w + offset + token * h, h, x);
  observe(-1, "embedding", x, h);
}
// Scratch: residual[h], normalized[h], qkv[width+2k], context[width].
// Cache: [layers, capacity, 2, kv_heads, head_dim].
extern "C" void arc_attention_v2(float *x, const float *w, float *cache,
                                 I offset, I qkv, I out, I bias, I qnorm,
                                 I knorm, I width, I layer, I pos, I cap, I h,
                                 I k, I d, float eps, float theta) {
  auto z = x + h, q = z + h, context = q + width + 2 * k;
  norm(z, x, w + offset, h, eps);
#ifdef MORPHARC_TRACE
  currentLayer = layer;
#endif
  observe(layer, "input_norm", z, h);
  project(q, w + qkv, z, width + 2 * k, h);
  // Offset zero belongs to the embedding. Optional layer operands follow it.
  if (bias)
    for (I j = 0; j < width + 2 * k; ++j)
      q[j] += w[bias + j];
  observe(layer, "q_proj", q, width);
  observe(layer, "k_proj", q + width, k);
  observe(layer, "v_proj", q + width + k, k);
  if (qnorm && knorm) {
    for (I j = 0; j < width + k; j += d)
      norm(q + j, q + j, w + (j < width ? qnorm : knorm), d, eps);
    observe(layer, "q_norm", q, width);
    observe(layer, "k_norm", q + width, k);
  }
  rotate(q, width + k, d, pos, theta);
  observe(layer, "q_rope", q, width);
  observe(layer, "k_rope", q + width, k);
  auto base = cache + layer * cap * 2 * k;
  std::copy_n(q + width, 2 * k, base + pos * 2 * k);
  for (I head = 0; head < width / d; head++) {
    auto dst = context + head * d;
    std::fill_n(dst, d, 0.f);
    float peak = -std::numeric_limits<float>::infinity(), mass = 0;
    // Online softmax avoids allocating a score matrix.
    for (I t = 0; t <= pos; t++) {
      auto key = base + 2 * t * k + (head / (width / k)) * d;
      float dot = 0;
      for (I j = 0; j < d; j++)
        dot += q[head * d + j] * key[j];
      dot /= std::sqrt(float(d));
      float next = std::max(peak, dot);
      float a = std::exp(peak - next), b = std::exp(dot - next);
      for (I j = 0; j < d; j++)
        dst[j] = dst[j] * a + key[k + j] * b;
      mass = a * mass + b;
      peak = next;
    }
    for (I j = 0; j < d; j++)
      dst[j] /= mass;
  }
  observe(layer, "context", context, width);
  project(x, w + out, context, h, width, 1);
  observe(layer, "attention_residual", x, h);
}
template <bool Relu>
static void feedForward(float *x, const float *w, I offset, I gate, I down, I h,
                        I f, float eps) {
  auto z = x + h, g = z + h;
  norm(z, x, w + offset, h, eps);
  observe(currentLayer, "post_norm", z, h);
  project(g, w + gate, z, 2 * f, h);
  observe(currentLayer, "gate_proj", g, f);
  observe(currentLayer, "up_proj", g + f, f);
#ifdef MORPHARC_TRACE
  for (I j = 0; j < f; j++)
    g[j] = Relu ? std::max(g[j], 0.f) : g[j] / (1 + std::exp(-g[j]));
  observe(currentLayer, "activation", g, f);
  for (I j = 0; j < f; j++)
    g[j] *= g[j + f];
  observe(currentLayer, "gated", g, f);
#else
  for (I j = 0; j < f; j++)
    g[j] = g[j] / (1 + std::exp(-g[j])) * g[j + f];
#endif
  project(x, w + down, g, h, f, 1);
  observe(currentLayer, "output", x, h);
}
extern "C" void arc_ffn(float *x, const float *w, I offset, I gate, I down, I h,
                        I f, float eps) {
  feedForward<false>(x, w, offset, gate, down, h, f, eps);
}
#ifdef MORPHARC_TRACE
extern "C" void arc_ffn_relu(float *x, const float *w, I offset, I gate, I down,
                             I h, I f, float eps) {
  feedForward<true>(x, w, offset, gate, down, h, f, eps);
}
#endif
extern "C" void arc_head(float *x, const float *w, float *logits, I offset,
                         I head, I h, I vocab, float eps) {
  norm(x + h, x, w + offset, h, eps);
  observe(-1, "final_norm", x + h, h);
  project(logits, w + head, x + h, vocab, h);
}
