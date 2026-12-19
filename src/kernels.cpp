#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
using I = int64_t;
#ifdef __APPLE__
extern int metal(int, const float *, const float *, float *, I, I, I);
#endif
// m rows of A, k reduction lanes, n contiguous columns of B.
static void gemm(const float *a, const float *b, float *out, I m, I n, I k,
                 I tile) {
  I i = 0;
#if defined(__ARM_NEON)
  // Keep a 4 x 16 output block in registers across the reduction.
  if (tile >= 16 && n % 16 == 0) {
    for (; i + 4 <= m; i += 4)
      for (I block = 0; block < n; block += tile)
        for (I j = block; j < std::min(n, block + tile); j += 16) {
          float32x4_t acc[4][4] = {};
          for (I p = 0; p < k; p++) {
            float32x4_t w[4];
#pragma clang loop unroll(full)
            for (int c = 0; c < 4; c++)
              w[c] = vld1q_f32(b + p * n + j + 4 * c);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) {
              float x = a[(i + r) * k + p];
#pragma clang loop unroll(full)
              for (int c = 0; c < 4; c++)
                acc[r][c] = vfmaq_n_f32(acc[r][c], w[c], x);
            }
          }
          for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
              vst1q_f32(out + (i + r) * n + j + 4 * c, acc[r][c]);
        }
  }
#endif
  for (; i < m; i++) {
    auto row = out + i * n;
    for (I j = 0; j < n; j += tile) {
      I end = std::min(n, j + tile);
      std::fill(row + j, row + end, 0.f);
      for (I p = 0; p < k; p++) {
        float x = a[i * k + p];
        auto w = b + p * n;
        I q = j;
#if defined(__ARM_NEON)
        for (; q + 4 <= end; q += 4)
          vst1q_f32(row + q,
                    vfmaq_n_f32(vld1q_f32(row + q), vld1q_f32(w + q), x));
#endif
        for (; q < end; q++)
          row[q] += x * w[q];
      }
    }
  }
}
extern "C" void dispatch(float *arena, I *trace, I index, I op, I x, I y, I z,
                         I m, I n, I k, I tile) {
  using namespace std::chrono;
  if (index && trace[index - 1] < 0) {
    trace[index] = -5;
    return;
  }
  auto start = steady_clock::now();
  auto a = arena + x, b = arena + y, out = arena + z;
  int error = 0;
#ifdef __APPLE__
  if (tile == 0)
    error = metal(op, a, b, out, m, n, k);
  else
#endif
    switch (op) {
    case 0:
      gemm(a, b, out, m, n, k, tile);
      break;
    case 1:
      for (I i = 0; i < m * n; i++)
        out[i] = a[i] + b[i % k];
      break;
    case 2:
      for (I i = 0; i < m * n; i++)
        out[i] = std::max(a[i], 0.f);
      break;
    case 3:
      for (I i = 0; i < m * n; i++)
        out[i] = a[i] / (1.f + std::exp(-a[i]));
      break;
    case 4:
      for (I i = 0; i < m * n; i++)
        out[i] = a[i] * b[i];
      break;
    case 5:
      for (I i = 0; i < m; i++) {
        auto in = a + i * n;
        float mx = *std::max_element(in, in + n), sum = 0;
        for (I j = 0; j < n; j++)
          sum += (out[i * n + j] = std::exp(in[j] - mx));
        for (I j = 0; j < n; j++)
          out[i * n + j] /= sum;
      }
      break;
    case 6:
    case 7:
      for (I i = 0; i < m * n; i++) {
        float v = a[i] + b[i % k];
        out[i] = op == 6 ? std::max(v, 0.f) : v / (1.f + std::exp(-v));
      }
      break;
    case 8:
      for (I i = 0; i < m * n; i++)
        out[i] = a[i] / (1.f + std::exp(-a[i])) * b[i];
      break;
    default:
      error = 1;
    }
  trace[index] =
      error ? -error
            : duration_cast<nanoseconds>(steady_clock::now() - start).count();
}
