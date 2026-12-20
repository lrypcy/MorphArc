#include "cpu.h"
#include "runtime.h"
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace arc {
Execution execute(const Graph &g, vector<Tensor> inputs, I workers) {
  if (workers < 1 || workers > 64)
    throw std::invalid_argument("invalid worker count");
  const auto &v = g.values;
  vector<vector<I>> users(v.size());
  vector<I> pending(v.size()), left(v.size()), ready;
  vector<Tensor> values(v.size());
  I remaining = 0, branches = 0;
  size_t input = 0;
  for (I i = 0; i < I(v.size()); ++i) {
    if (v[i].op == Input) {
      if (input >= inputs.size() || inputs[input].size() != size_t(v[i].size()))
        throw std::invalid_argument("invalid VM input size");
      values[i] = std::move(inputs[input++]);
    } else if (v[i].offset >= 0) {
      ++remaining;
      auto depend = [&](I a) {
        ++left[a];
        if (v[a].op != Input) {
          users[a].push_back(i);
          ++pending[i];
        }
      };
      depend(v[i].a);
      if (v[i].b >= 0 && v[i].b != v[i].a)
        depend(v[i].b);
      if (pending[i] == 2)
        ++branches;
      if (!pending[i])
        ready.push_back(i);
    }
  }
  if (input != inputs.size() || ready.empty())
    throw std::invalid_argument("invalid VM graph");
  Execution result;
  result.events.reserve(remaining);
  std::mutex mutex;
  std::condition_variable changed;
  std::exception_ptr failure;
  auto worker = [&] {
    try {
      for (;;) {
        std::unique_lock lock(mutex);
        changed.wait(lock,
                     [&] { return failure || !remaining || !ready.empty(); });
        if (failure || !remaining)
          return;
        I id = ready.back();
        ready.pop_back();
        lock.unlock();
        const Value &node = v[id];
        I a = node.a, b = node.b < 0 ? a : node.b;
        I k = node.op == Matmul ? v[a].shape[1] : v[b].size();
        Tensor out(node.size());
        auto now = [] {
          using namespace std::chrono;
          return duration_cast<nanoseconds>(
                     steady_clock::now().time_since_epoch())
              .count();
        };
        I start = now();
        if (cpuKernel(node.op, values[a].data(), values[b].data(), out.data(),
                      node.shape[0], node.shape[1], k, 64))
          throw std::runtime_error("unknown VM kernel");
        I duration = now() - start;
        lock.lock();
        values[id] = std::move(out);
        result.events.push_back({id, start, duration});
        // A value stays alive until every reader has completed its kernel.
        if (!--left[a])
          Tensor{}.swap(values[a]);
        if (b != a && !--left[b])
          Tensor{}.swap(values[b]);
        for (auto user : users[id])
          if (!--pending[user])
            ready.push_back(user);
        --remaining;
        lock.unlock();
        changed.notify_all();
      }
    } catch (...) {
      std::lock_guard lock(mutex);
      failure = std::current_exception();
      changed.notify_all();
    }
  };
  // A single-output DAG can grow one extra live branch per binary join.
  I count = std::min(workers, branches + 1);
  {
    // Older Apple libc++ releases lack jthread. Join even if a later
    // thread creation fails, before any captured run state is destroyed.
    struct Workers {
      vector<std::thread> threads;
      ~Workers() {
        for (auto &thread : threads)
          thread.join();
      }
    } pool;
    pool.threads.reserve(count - 1);
    for (I i = 1; i < count; ++i)
      pool.threads.emplace_back(worker);
    worker();
  }
  if (failure)
    std::rethrow_exception(failure);
  result.output = std::move(values.at(g.output));
  return result;
}
} // namespace arc
