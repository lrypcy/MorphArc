#include "graph.h"
#include <algorithm>
#include <charconv>
#include <map>
#include <set>
#include <sstream>

namespace arc {
namespace {
using Row = vector<string>;
struct Macro {
  Row parameters;
  vector<Row> body;
  std::set<string> names;
};
void require(bool condition, const string &message) {
  if (!condition)
    throw std::invalid_argument(message);
}
bool identifier(const string &name) {
  return !name.empty() &&
         name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRST"
                                "UVWXYZ0123456789_") == string::npos;
}
string reg(const string &s) {
  require(s.starts_with('%') && identifier(s.substr(1)),
          "invalid register " + s);
  return s.substr(1);
}
I dimension(const string &s) {
  I n;
  auto end = s.data() + s.size();
  auto parsed = std::from_chars(s.data(), end, n);
  require(parsed.ec == std::errc{} && parsed.ptr == end && n > 0,
          "invalid dimension " + s);
  return n;
}
bool primitive(const string &op) {
  return std::find(std::begin(ops), std::end(ops), op) != std::end(ops);
}
} // namespace
Graph assemble(const string &text) {
  Source src;
  std::set<string> globals;
  std::map<string, Macro> macros;
  Macro *current = nullptr;
  std::istringstream file(text);
  string line;
  I lineNo = 0;
  try {
    while (std::getline(file, line)) {
      ++lineNo;
      std::istringstream in(line.substr(0, line.find('#')));
      Row t;
      for (string token; in >> token;)
        t.push_back(token);
      if (t.empty())
        continue;
      require(src.output.empty(), "unexpected content after return");
      auto &op = t[0];
      if (op == ".op") {
        require(!current && t.size() >= 3 && identifier(t[1]) &&
                    !primitive(t[1]) && !macros.contains(t[1]),
                "invalid or duplicate instruction definition");
        current = &macros[t[1]];
        for (size_t j = 2; j < t.size(); ++j) {
          auto key = reg(t[j]);
          require(current->names.insert(key).second, "duplicate parameter");
          current->parameters.push_back(key);
        }
      } else if (op == ".end") {
        require(current && !current->body.empty() && t.size() == 1,
                "unexpected end or empty definition");
        current = nullptr;
      } else if (op == ".input") {
        require(!current && t.size() == 4 && src.nodes.empty(),
                "expected input register, rows and columns before code");
        require(globals.insert(reg(t[1])).second, "duplicate input");
        src.inputs.emplace_back(reg(t[1]),
                                Shape{dimension(t[2]), dimension(t[3])});
      } else if (op == ".return") {
        require(!current && t.size() == 2, "expected one result");
        src.output = reg(t[1]);
      } else {
        require(t.size() >= 3, "expected result and operands");
        Row row{reg(t[1]), op};
        for (size_t j = 2; j < t.size(); ++j)
          row.push_back(reg(t[j]));
        if (!current) {
          for (size_t j = 2; j < row.size(); ++j)
            require(globals.contains(row[j]), "undefined operand " + row[j]);
          require(globals.insert(row[0]).second,
                  "duplicate register " + row[0]);
        }
        if (primitive(op)) {
          bool unary = op == "relu" || op == "silu" || op == "softmax";
          require(row.size() == (unary ? 3 : 4), "wrong arity for " + op);
          if (current) {
            for (size_t j = 2; j < row.size(); ++j)
              require(current->names.contains(row[j]),
                      "unknown local operand " + row[j]);
            require(current->names.insert(row[0]).second,
                    "duplicate local register");
            current->body.push_back(row);
          } else
            src.nodes.push_back(row);
        } else {
          require(!current && macros.contains(op),
                  "unknown or nested instruction " + op);
          const auto &macro = macros.at(op);
          require(macro.parameters.size() == row.size() - 2,
                  "wrong arity for " + op);
          std::map<string, string> names;
          for (size_t j = 0; j < macro.parameters.size(); ++j)
            names[macro.parameters[j]] = row[j + 2];
          require(macro.body.size() <= 100000 - src.nodes.size(),
                  "instruction limit exceeded");
          for (const auto &instruction : macro.body) {
            auto dst = &instruction == &macro.body.back()
                           ? row[0]
                           : "$tmp" + std::to_string(src.nodes.size());
            Row expanded{dst, instruction[1]};
            for (size_t j = 2; j < instruction.size(); ++j)
              expanded.push_back(names.at(instruction[j]));
            names[instruction[0]] = dst;
            src.nodes.push_back(std::move(expanded));
          }
        }
        require(src.nodes.size() <= 100000, "instruction limit exceeded");
      }
    }
    require(!current && !src.output.empty(), "missing .end or .return");
  } catch (const std::invalid_argument &e) {
    throw std::invalid_argument("assembly line " + std::to_string(lineNo) +
                                ": " + e.what());
  }
  return verify(src);
}
} // namespace arc
