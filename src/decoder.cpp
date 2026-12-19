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
}
// Scratch: residual[h], normalized[h], qkv[h+2k], context[h].
// Cache: [layers, capacity, 2, kv_heads, head_dim].
extern "C" void arc_attention(float *x, const float *w, float *cache, I offset,
                              I qkv, I out, I layer, I pos, I cap, I h, I k,
                              I d, float eps, float theta) {
  auto z = x + h, q = z + h, context = q + h + 2 * k;
  norm(z, x, w + offset, h, eps);
  project(q, w + qkv, z, h + 2 * k, h);
  rotate(q, h + k, d, pos, theta);
  auto base = cache + layer * cap * 2 * k;
  std::copy_n(q + h, 2 * k, base + pos * 2 * k);
  for (I head = 0; head < h / d; head++) {
    auto dst = context + head * d;
    std::fill_n(dst, d, 0.f);
    float peak = -std::numeric_limits<float>::infinity(), mass = 0;
    // Online softmax avoids allocating a score matrix.
    for (I t = 0; t <= pos; t++) {
      auto key = base + 2 * t * k + (head / (h / k)) * d;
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
  project(x, w + out, context, h, h, 1);
}
extern "C" void arc_ffn(float *x, const float *w, I offset, I gate, I down, I h,
                        I f, float eps) {
  auto z = x + h, g = z + h;
  norm(z, x, w + offset, h, eps);
  project(g, w + gate, z, 2 * f, h);
  for (I j = 0; j < f; j++)
    g[j] = g[j] / (1 + std::exp(-g[j])) * g[j + f];
  project(x, w + down, g, h, f, 1);
}
extern "C" void arc_head(float *x, const float *w, float *logits, I offset,
                         I head, I h, I vocab, float eps) {
  norm(x + h, x, w + offset, h, eps);
  project(logits, w + head, x + h, vocab, h);
}
