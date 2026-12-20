#include "partition.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace arc {
namespace {
struct Mapping {
  const char *base;
  I size;
  explicit Mapping(const string &path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
      throw std::invalid_argument("cannot open shard");
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
      close(fd);
      throw std::invalid_argument("invalid shard file");
    }
    size = st.st_size;
    base = static_cast<const char *>(
        mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (base == MAP_FAILED)
      throw std::runtime_error("cannot map shard");
  }
  ~Mapping() { munmap(const_cast<char *>(base), size); }
  Mapping(const Mapping &) = delete;
};
struct Output {
  int fd;
  explicit Output(const string &file)
      : fd(open(file.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600)) {
    if (fd < 0)
      throw std::system_error(errno, std::generic_category(),
                              "cannot create output shard");
  }
  void put(const char *p, size_t bytes) {
    while (bytes) {
      auto n = write(fd, p, std::min<size_t>(bytes, 1 << 23));
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0)
        throw std::system_error(n == 0 ? EIO : errno, std::generic_category(),
                                "cannot write output shard");
      bytes -= n;
      p += n;
    }
  }
  ~Output() { close(fd); }
};
struct Piece {
  Region r;
  const char *data;
};
using Index = std::map<string, vector<Piece>>;
void transfer(Output &out, const Region &dst, const vector<Piece> &sources,
              I bytes) {
  // Group intersections by column. Each source tensor uses one sharding axis.
  // Copy stripes of at most 4 MiB (or a single very wide row).
  I stride = dst.width * bytes;
  I block = std::max<I>(1, (4 << 20) / stride);
  vector<char> scratch(std::min(block, dst.height) * stride);
  for (I first = dst.row; first < dst.row + dst.height; first += block) {
    I last = std::min(first + block, dst.row + dst.height), copied = 0;
    for (auto &[s, data] : sources) {
      if (s.rows != dst.rows || s.cols != dst.cols)
        throw std::invalid_argument("incompatible tensor dimensions");
      I start = std::max(s.row, first), end = std::min(s.row + s.height, last);
      I lo = std::max(s.col, dst.col),
        hi = std::min(s.col + s.width, dst.col + dst.width);
      if (start >= end || lo >= hi)
        continue;
      for (I row = start; row < end; ++row)
        std::memcpy(scratch.data() + (row - first) * stride +
                        (lo - dst.col) * bytes,
                    data + ((row - s.row) * s.width + lo - s.col) * bytes,
                    (hi - lo) * bytes);
      copied += (end - start) * (hi - lo);
    }
    if (copied != (last - first) * dst.width)
      throw std::invalid_argument("incomplete tensor coverage");
    out.put(scratch.data(), copied * bytes);
  }
}
} // namespace
void redistribute(const Decoder &src, const vector<Locations> &files,
                  const Decoder &dst, I rank, const string &header,
                  const string &path) {
  if (src.family != dst.family || src.layers != dst.layers ||
      src.tied != dst.tied || src.bytes != dst.bytes || src.dim != dst.dim ||
      src.hidden != dst.hidden || src.ffn != dst.ffn ||
      src.width != dst.width || src.kv != dst.kv || src.vocab != dst.vocab ||
      I(files.size()) != rankCount(src))
    throw std::invalid_argument("incompatible reshard request");
  std::map<string, std::unique_ptr<Mapping>> maps;
  Index index;
  for (I i = 0; i < I(files.size()); ++i) {
    std::map<string, I> consumed;
    for (auto &s : regions(src, i)) {
      auto &file = files[i].at(s.key);
      auto &map = maps[file.path];
      if (!map)
        map = std::make_unique<Mapping>(file.path);
      I &offset = consumed[s.key], length = s.height * s.width * src.bytes;
      if (file.bytes < 0 || file.offset < 0 || file.offset > map->size ||
          file.bytes > map->size - file.offset || length > file.bytes - offset)
        throw std::invalid_argument("invalid tensor storage");
      auto data = map->base + file.offset + offset;
      offset += length;
      auto &pieces = index[s.source];
      auto replica = std::find_if(pieces.begin(), pieces.end(), [&](auto &p) {
        return p.r.row == s.row && p.r.col == s.col;
      });
      if (replica == pieces.end())
        pieces.push_back({s, data});
      else if (replica->r.height != s.height || replica->r.width != s.width ||
               std::memcmp(replica->data, data, length))
        throw std::invalid_argument("conflicting replica: " + s.source);
    }
    for (auto &[key, file] : files[i])
      if (consumed.at(key) != file.bytes)
        throw std::invalid_argument("unexpected packed tensor length");
  }
  auto targets = regions(dst, rank);
  Output out(path);
  uint64_t size = header.size();
  unsigned char prefix[8];
  for (int i = 0; i < 8; ++i)
    prefix[i] = size >> (8 * i);
  out.put(reinterpret_cast<char *>(prefix), 8);
  out.put(header.data(), header.size());
  for (const auto &target : targets)
    transfer(out, target, index.at(target.source), dst.bytes);
}
} // namespace arc
