#pragma once

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tge::cli {

/// Minimal dependency-free JSON DOM used by the HTTP server. Only the shapes
/// OpenAI-compatible request/response bodies need are supported: objects,
/// arrays, strings (with \uXXXX escapes), numbers, booleans and null.
struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<JsonValue> array;
  std::vector<std::pair<std::string, JsonValue>> object;

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  const JsonValue* find(std::string_view key) const {
    if (type != Type::Object) {
      return nullptr;
    }
    for (const auto& entry : object) {
      if (entry.first == key) {
        return &entry.second;
      }
    }
    return nullptr;
  }

  const JsonValue* at(std::size_t index) const {
    if (type != Type::Array || index >= array.size()) {
      return nullptr;
    }
    return &array[index];
  }
};

/// Serializes `text` as a quoted JSON string (RFC 8259 escaping).
inline std::string json_quote(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 8);
  out.push_back('"');
  for (const unsigned char byte : text) {
    switch (byte) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (byte < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(byte >> 4) & 0x0F]);
          out.push_back(kHex[byte & 0x0F]);
        } else {
          out.push_back(static_cast<char>(byte));
        }
    }
  }
  out.push_back('"');
  return out;
}

class JsonParser {
 public:
  explicit JsonParser(std::string_view text) : text_(text) {}

  bool parse(JsonValue& out, std::string& error) {
    skip_space();
    if (!parse_value(out, 0)) {
      error = error_.empty() ? "invalid JSON" : error_;
      return false;
    }
    skip_space();
    if (position_ != text_.size()) {
      error = "trailing characters after JSON value";
      return false;
    }
    return true;
  }

 private:
  static constexpr int kMaxDepth = 64;

  void skip_space() {
    while (position_ < text_.size()) {
      const char ch = text_[position_];
      if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') {
        ++position_;
      } else {
        break;
      }
    }
  }

  bool fail(const char* message) {
    if (error_.empty()) {
      error_ = message;
    }
    return false;
  }

  bool parse_value(JsonValue& out, int depth) {
    if (depth > kMaxDepth) {
      return fail("JSON nesting too deep");
    }
    if (position_ >= text_.size()) {
      return fail("unexpected end of JSON");
    }
    const char ch = text_[position_];
    if (ch == '{') {
      return parse_object(out, depth);
    }
    if (ch == '[') {
      return parse_array(out, depth);
    }
    if (ch == '"') {
      out.type = JsonValue::Type::String;
      return parse_string(out.string);
    }
    if (ch == 't' && text_.substr(position_, 4) == "true") {
      position_ += 4;
      out.type = JsonValue::Type::Bool;
      out.boolean = true;
      return true;
    }
    if (ch == 'f' && text_.substr(position_, 5) == "false") {
      position_ += 5;
      out.type = JsonValue::Type::Bool;
      out.boolean = false;
      return true;
    }
    if (ch == 'n' && text_.substr(position_, 4) == "null") {
      position_ += 4;
      out.type = JsonValue::Type::Null;
      return true;
    }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
      return parse_number(out);
    }
    return fail("unexpected JSON token");
  }

  bool parse_number(JsonValue& out) {
    const std::size_t start = position_;
    if (text_[position_] == '-') {
      ++position_;
    }
    if (position_ >= text_.size() ||
        !std::isdigit(static_cast<unsigned char>(text_[position_]))) {
      return fail("invalid JSON number");
    }
    if (text_[position_] == '0' && position_ + 1 < text_.size() &&
        std::isdigit(static_cast<unsigned char>(text_[position_ + 1]))) {
      return fail("leading zero in JSON number");
    }
    while (position_ < text_.size() &&
           std::isdigit(static_cast<unsigned char>(text_[position_]))) {
      ++position_;
    }
    if (position_ < text_.size() && text_[position_] == '.') {
      ++position_;
      if (position_ >= text_.size() ||
          !std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        return fail("invalid JSON number");
      }
      while (position_ < text_.size() &&
             std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        ++position_;
      }
    }
    if (position_ < text_.size() &&
        (text_[position_] == 'e' || text_[position_] == 'E')) {
      ++position_;
      if (position_ < text_.size() &&
          (text_[position_] == '+' || text_[position_] == '-')) {
        ++position_;
      }
      if (position_ >= text_.size() ||
          !std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        return fail("invalid JSON number");
      }
      while (position_ < text_.size() &&
             std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        ++position_;
      }
    }
    const std::string token(text_.substr(start, position_ - start));
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0' || !std::isfinite(value)) {
      return fail("invalid JSON number");
    }
    out.type = JsonValue::Type::Number;
    out.number = value;
    return true;
  }

  static void append_utf8(std::string& out, unsigned int code_point) {
    if (code_point <= 0x7F) {
      out.push_back(static_cast<char>(code_point));
    } else if (code_point <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
      out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    } else if (code_point <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
      out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
      out.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    }
  }

  bool parse_hex4(unsigned int& value) {
    if (position_ + 4 > text_.size()) {
      return fail("truncated \\u escape");
    }
    value = 0;
    for (int i = 0; i < 4; ++i) {
      const char ch = text_[position_++];
      value <<= 4;
      if (ch >= '0' && ch <= '9') {
        value |= static_cast<unsigned int>(ch - '0');
      } else if (ch >= 'a' && ch <= 'f') {
        value |= static_cast<unsigned int>(ch - 'a' + 10);
      } else if (ch >= 'A' && ch <= 'F') {
        value |= static_cast<unsigned int>(ch - 'A' + 10);
      } else {
        return fail("invalid \\u escape");
      }
    }
    return true;
  }

  bool parse_string(std::string& out) {
    if (text_[position_] != '"') {
      return fail("expected JSON string");
    }
    ++position_;
    out.clear();
    while (position_ < text_.size()) {
      const unsigned char ch = static_cast<unsigned char>(text_[position_++]);
      if (ch == '"') {
        return true;
      }
      if (ch < 0x20) {
        return fail("unescaped control character in JSON string");
      }
      if (ch != '\\') {
        out.push_back(static_cast<char>(ch));
        continue;
      }
      if (position_ >= text_.size()) {
        return fail("truncated JSON escape");
      }
      const char esc = text_[position_++];
      switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          unsigned int code = 0;
          if (!parse_hex4(code)) {
            return false;
          }
          if (code >= 0xD800 && code <= 0xDBFF) {
            if (position_ + 2 > text_.size() || text_[position_] != '\\' ||
                text_[position_ + 1] != 'u') {
              return fail("unpaired UTF-16 surrogate in JSON string");
            }
            position_ += 2;
            unsigned int low = 0;
            if (!parse_hex4(low)) {
              return false;
            }
            if (low < 0xDC00 || low > 0xDFFF) {
              return fail("invalid UTF-16 surrogate pair in JSON string");
            }
            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
          } else if (code >= 0xDC00 && code <= 0xDFFF) {
            return fail("unpaired UTF-16 surrogate in JSON string");
          }
          append_utf8(out, code);
          break;
        }
        default:
          return fail("invalid JSON escape");
      }
    }
    return fail("unterminated JSON string");
  }

  bool parse_array(JsonValue& out, int depth) {
    ++position_;
    out.type = JsonValue::Type::Array;
    out.array.clear();
    skip_space();
    if (position_ < text_.size() && text_[position_] == ']') {
      ++position_;
      return true;
    }
    while (true) {
      JsonValue item;
      skip_space();
      if (!parse_value(item, depth + 1)) {
        return false;
      }
      out.array.push_back(std::move(item));
      skip_space();
      if (position_ >= text_.size()) {
        return fail("unterminated JSON array");
      }
      if (text_[position_] == ',') {
        ++position_;
        continue;
      }
      if (text_[position_] == ']') {
        ++position_;
        return true;
      }
      return fail("expected ',' or ']' in JSON array");
    }
  }

  bool parse_object(JsonValue& out, int depth) {
    ++position_;
    out.type = JsonValue::Type::Object;
    out.object.clear();
    skip_space();
    if (position_ < text_.size() && text_[position_] == '}') {
      ++position_;
      return true;
    }
    while (true) {
      skip_space();
      if (position_ >= text_.size() || text_[position_] != '"') {
        return fail("expected string key in JSON object");
      }
      std::string key;
      if (!parse_string(key)) {
        return false;
      }
      skip_space();
      if (position_ >= text_.size() || text_[position_] != ':') {
        return fail("expected ':' after JSON object key");
      }
      ++position_;
      skip_space();
      JsonValue value;
      if (!parse_value(value, depth + 1)) {
        return false;
      }
      out.object.emplace_back(std::move(key), std::move(value));
      skip_space();
      if (position_ >= text_.size()) {
        return fail("unterminated JSON object");
      }
      if (text_[position_] == ',') {
        ++position_;
        continue;
      }
      if (text_[position_] == '}') {
        ++position_;
        return true;
      }
      return fail("expected ',' or '}' in JSON object");
    }
  }

  std::string_view text_;
  std::size_t position_ = 0;
  std::string error_;
};

inline bool parse_json(std::string_view text, JsonValue& out, std::string& error) {
  JsonParser parser(text);
  return parser.parse(out, error);
}

}  // namespace tge::cli
