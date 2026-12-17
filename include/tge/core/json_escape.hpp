#pragma once

// Shared JSON string escaper. Both `tge info --json` (core CPU report) and the
// OpenAI-compatible server emit JSON; one implementation keeps control
// characters escaped to \u00XX so either surface stays valid JSON.

#include <cstdio>
#include <string>
#include <string_view>

namespace tge::core {

inline std::string json_escape(std::string_view text) {
  std::string escaped;
  escaped.reserve(text.size() + 8);
  for (const char letter : text) {
    const auto byte = static_cast<unsigned char>(letter);
    switch (byte) {
      case '"':
        escaped += "\\\"";
        break;
      case '\\':
        escaped += "\\\\";
        break;
      case '\b':
        escaped += "\\b";
        break;
      case '\f':
        escaped += "\\f";
        break;
      case '\n':
        escaped += "\\n";
        break;
      case '\r':
        escaped += "\\r";
        break;
      case '\t':
        escaped += "\\t";
        break;
      default:
        if (byte < 0x20) {
          char buffer[7];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                        static_cast<unsigned>(byte));
          escaped += buffer;
        } else {
          escaped.push_back(letter);
        }
    }
  }
  return escaped;
}

}  // namespace tge::core
