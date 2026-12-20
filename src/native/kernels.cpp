#include "runtime/cpu.h"
#include <chrono>
using I = int64_t;
#ifdef __APPLE__
extern int metal(int, const float *, const float *, float *, I, I, I);
#endif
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
    error = arc::cpuKernel(op, a, b, out, m, n, k, tile);
  trace[index] =
      error ? -error
            : duration_cast<nanoseconds>(steady_clock::now() - start).count();
}
