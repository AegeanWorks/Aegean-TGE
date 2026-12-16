#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

#include "http_json.hpp"
#include "tge/models/sampling.hpp"

namespace tge::cli {

inline constexpr std::string_view kChatmlStart = "<|im_start|>";
inline constexpr std::string_view kChatmlEnd = "<|im_end|>";

struct ChatMessage {
  std::string role;
  std::string content;
};

/// OpenAI-compatible generation request extracted from a JSON body.
struct GenerationRequest {
  bool chat = false;
  std::string prompt;
  std::vector<ChatMessage> messages;
  int max_tokens = 256;
  bool stream = false;
  bool include_usage = false;
  std::vector<std::string> stop;
  tge::models::SamplingParams sampling;
};

inline bool valid_chat_role(std::string_view role) {
  return role == "system" || role == "user" || role == "assistant" ||
         role == "developer" || role == "tool";
}

/// Text form of the ChatML prompt used by Qwen2.5 chat models. The server
/// tokenizes the markers with special-token matching on and each message
/// content with it off, so user text cannot forge turn boundaries; this text
/// builder documents and tests the exact template.
inline std::string build_chatml_prompt(const std::vector<ChatMessage>& messages) {
  std::string prompt;
  for (const ChatMessage& message : messages) {
    prompt.append(kChatmlStart);
    prompt.append(message.role);
    prompt.push_back('\n');
    prompt.append(message.content);
    prompt.append(kChatmlEnd);
    prompt.push_back('\n');
  }
  prompt.append(kChatmlStart);
  prompt.append("assistant\n");
  return prompt;
}

inline bool read_integer_field(const JsonValue& root, std::string_view key,
                               int& out) {
  const JsonValue* value = root.find(key);
  if (value == nullptr || value->is_null()) {
    return true;
  }
  if (!value->is_number()) {
    return false;
  }
  const double raw = value->number;
  if (raw != std::floor(raw) || raw < -2147483648.0 || raw > 2147483647.0) {
    return false;
  }
  out = static_cast<int>(raw);
  return true;
}

inline bool read_number_field(const JsonValue& root, std::string_view key,
                              float& out) {
  const JsonValue* value = root.find(key);
  if (value == nullptr || value->is_null()) {
    return true;
  }
  if (!value->is_number()) {
    return false;
  }
  out = static_cast<float>(value->number);
  return true;
}

inline bool parse_messages(const JsonValue* messages, std::vector<ChatMessage>& out,
                           std::string& error) {
  if (messages == nullptr || !messages->is_array() || messages->array.empty()) {
    error = "messages must be a non-empty array";
    return false;
  }
  if (messages->array.size() > 256) {
    error = "too many messages (max 256)";
    return false;
  }
  std::size_t total = 0;
  for (const JsonValue& item : messages->array) {
    if (!item.is_object()) {
      error = "each message must be an object";
      return false;
    }
    const JsonValue* role = item.find("role");
    if (role == nullptr || !role->is_string() || !valid_chat_role(role->string)) {
      error = "message role must be system|user|assistant|developer|tool";
      return false;
    }
    const JsonValue* content = item.find("content");
    std::string text;
    if (content == nullptr) {
      error = "message content is required";
      return false;
    }
    if (content->is_string()) {
      text = content->string;
    } else if (content->is_null()) {
      text.clear();
    } else if (content->is_array()) {
      // OpenAI multimodal content parts: concatenate the text parts.
      for (const JsonValue& part : content->array) {
        if (!part.is_object()) {
          error = "content part must be an object";
          return false;
        }
        const JsonValue* type = part.find("type");
        const JsonValue* part_text = part.find("text");
        if (type != nullptr && type->is_string() && type->string == "text" &&
            part_text != nullptr && part_text->is_string()) {
          text.append(part_text->string);
        }
      }
    } else {
      error = "message content must be a string or content-part array";
      return false;
    }
    total += text.size();
    if (total > 4 * 1024 * 1024) {
      error = "message content too large";
      return false;
    }
    out.push_back(ChatMessage{role->string, std::move(text)});
  }
  return true;
}

inline bool parse_stop_field(const JsonValue* stop, std::vector<std::string>& out,
                             std::string& error) {
  if (stop == nullptr || stop->is_null()) {
    return true;
  }
  if (stop->is_string()) {
    if (!stop->string.empty()) {
      out.push_back(stop->string);
    }
  } else if (stop->is_array()) {
    for (const JsonValue& item : stop->array) {
      if (!item.is_string()) {
        error = "stop entries must be strings";
        return false;
      }
      if (!item.string.empty()) {
        out.push_back(item.string);
      }
    }
  } else {
    error = "stop must be a string or an array of strings";
    return false;
  }
  if (out.size() > 4) {
    error = "at most 4 stop sequences are supported";
    return false;
  }
  for (const std::string& seq : out) {
    if (seq.size() > 256) {
      error = "stop sequence too long (max 256)";
      return false;
    }
  }
  return true;
}

inline bool parse_generation_request(const JsonValue& root, bool chat,
                                     GenerationRequest& out, std::string& error) {
  if (!root.is_object()) {
    error = "request body must be a JSON object";
    return false;
  }
  out = GenerationRequest{};
  out.chat = chat;

  const JsonValue* model = root.find("model");
  if (model != nullptr && !model->is_null() && !model->is_string()) {
    error = "model must be a string";
    return false;
  }

  if (chat) {
    if (!parse_messages(root.find("messages"), out.messages, error)) {
      return false;
    }
  } else {
    const JsonValue* prompt = root.find("prompt");
    if (prompt == nullptr || !prompt->is_string() || prompt->string.empty()) {
      error = "prompt must be a non-empty string";
      return false;
    }
    if (prompt->string.size() > 4 * 1024 * 1024) {
      error = "prompt too large";
      return false;
    }
    out.prompt = prompt->string;
  }

  int max_tokens = 256;
  const JsonValue* max_tokens_field = root.find("max_tokens");
  if (max_tokens_field != nullptr && !max_tokens_field->is_null()) {
    int parsed = 0;
    if (!read_integer_field(root, "max_tokens", parsed)) {
      error = "max_tokens must be an integer";
      return false;
    }
    max_tokens = parsed;
  }
  const JsonValue* max_completion_field = root.find("max_completion_tokens");
  if (max_completion_field != nullptr && !max_completion_field->is_null()) {
    int parsed = 0;
    if (!read_integer_field(root, "max_completion_tokens", parsed)) {
      error = "max_completion_tokens must be an integer";
      return false;
    }
    max_tokens = parsed;
  }
  if (max_tokens < 1 || max_tokens > 1000000) {
    error = "max_tokens must be between 1 and 1000000";
    return false;
  }
  out.max_tokens = max_tokens;

  const JsonValue* n_field = root.find("n");
  if (n_field != nullptr && !n_field->is_null()) {
    int n_value = 1;
    if (!read_integer_field(root, "n", n_value) || n_value != 1) {
      error = "only n=1 is supported";
      return false;
    }
  }

  float temperature = 0.0F;
  if (!read_number_field(root, "temperature", temperature) || temperature < 0.0F ||
      temperature > 2.0F) {
    error = "temperature must be a number between 0 and 2";
    return false;
  }
  out.sampling.temperature = temperature;

  float top_p = 1.0F;
  if (!read_number_field(root, "top_p", top_p) || top_p <= 0.0F || top_p > 1.0F) {
    error = "top_p must be a number in (0, 1]";
    return false;
  }
  out.sampling.top_p = top_p;

  int top_k = 0;
  if (!read_integer_field(root, "top_k", top_k) || top_k < 0) {
    error = "top_k must be a non-negative integer";
    return false;
  }
  out.sampling.top_k = top_k;

  float min_p = 0.0F;
  if (!read_number_field(root, "min_p", min_p) || min_p < 0.0F || min_p > 1.0F) {
    error = "min_p must be a number between 0 and 1";
    return false;
  }
  out.sampling.min_p = min_p;

  float repeat_penalty = 1.0F;
  if (!read_number_field(root, "repeat_penalty", repeat_penalty) ||
      repeat_penalty <= 0.0F) {
    error = "repeat_penalty must be positive";
    return false;
  }
  out.sampling.repeat_penalty = repeat_penalty;

  int penalty_window = out.sampling.penalty_window;
  if (!read_integer_field(root, "penalty_window", penalty_window) ||
      penalty_window < 0) {
    error = "penalty_window must be a non-negative integer";
    return false;
  }
  out.sampling.penalty_window = penalty_window;

  const JsonValue* seed_field = root.find("seed");
  if (seed_field != nullptr && !seed_field->is_null()) {
    if (!seed_field->is_number() || seed_field->number != std::floor(seed_field->number) ||
        seed_field->number < -9223372036854775808.0 ||
        seed_field->number > 9223372036854775807.0) {
      error = "seed must be an integer";
      return false;
    }
    out.sampling.seed = static_cast<std::uint32_t>(static_cast<std::uint64_t>(seed_field->number));
  }

  const JsonValue* stream = root.find("stream");
  if (stream != nullptr && !stream->is_null()) {
    if (!stream->is_bool()) {
      error = "stream must be a boolean";
      return false;
    }
    out.stream = stream->boolean;
  }

  const JsonValue* stream_options = root.find("stream_options");
  if (stream_options != nullptr && !stream_options->is_null()) {
    if (!stream_options->is_object()) {
      error = "stream_options must be an object";
      return false;
    }
    const JsonValue* include_usage = stream_options->find("include_usage");
    if (include_usage != nullptr && !include_usage->is_null()) {
      if (!include_usage->is_bool()) {
        error = "stream_options.include_usage must be a boolean";
        return false;
      }
      out.include_usage = include_usage->boolean;
    }
  }

  if (!parse_stop_field(root.find("stop"), out.stop, error)) {
    return false;
  }
  try {
    tge::models::validate_sampling_params(out.sampling, nullptr, 0);
  } catch (const std::exception& exc) {
    error = exc.what();
    return false;
  }
  return true;
}

inline std::string format_health_json() { return "{\"status\":\"ok\"}"; }

inline std::string format_models_json(const std::string& model_id,
                                      long long created) {
  return "{\"object\":\"list\",\"data\":[{\"id\":" + json_quote(model_id) +
         ",\"object\":\"model\",\"created\":" + std::to_string(created) +
         ",\"owned_by\":\"aegean-tge\"}]}";
}

inline std::string format_error_json(const std::string& message,
                                     const std::string& type) {
  return "{\"error\":{\"message\":" + json_quote(message) +
         ",\"type\":" + json_quote(type) + ",\"param\":null,\"code\":null}}";
}

inline std::string format_completion_json(const std::string& id,
                                          const std::string& model,
                                          long long created,
                                          const std::string& content,
                                          const std::string& finish_reason,
                                          int prompt_tokens,
                                          int completion_tokens) {
  return "{\"id\":" + json_quote(id) +
         ",\"object\":\"chat.completion\",\"created\":" +
         std::to_string(created) + ",\"model\":" + json_quote(model) +
         ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
         "\"content\":" +
         json_quote(content) + "},\"finish_reason\":" +
         json_quote(finish_reason) + "}],\"usage\":{\"prompt_tokens\":" +
         std::to_string(prompt_tokens) +
         ",\"completion_tokens\":" + std::to_string(completion_tokens) +
         ",\"total_tokens\":" +
         std::to_string(prompt_tokens + completion_tokens) + "}}";
}

inline std::string format_text_completion_json(
    const std::string& id, const std::string& model, long long created,
    const std::string& text, const std::string& finish_reason,
    int prompt_tokens, int completion_tokens) {
  return "{\"id\":" + json_quote(id) +
         ",\"object\":\"text_completion\",\"created\":" +
         std::to_string(created) + ",\"model\":" + json_quote(model) +
         ",\"choices\":[{\"index\":0,\"text\":" + json_quote(text) +
         ",\"logprobs\":null,\"finish_reason\":" + json_quote(finish_reason) +
         "}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
         ",\"completion_tokens\":" + std::to_string(completion_tokens) +
         ",\"total_tokens\":" +
         std::to_string(prompt_tokens + completion_tokens) + "}}";
}

inline std::string format_completion_chunk(const std::string& id,
                                           const std::string& model,
                                           long long created,
                                           const std::string& delta_content,
                                           bool first_chunk,
                                           const std::string& finish_reason) {
  // An empty `finish_reason` encodes JSON null (still streaming).
  std::string delta = "{";
  if (first_chunk) {
    delta += "\"role\":\"assistant\",";
  }
  delta += "\"content\":" + json_quote(delta_content) + "}";
  const std::string reason =
      finish_reason.empty() ? "null" : json_quote(finish_reason);
  return "{\"id\":" + json_quote(id) +
         ",\"object\":\"chat.completion.chunk\",\"created\":" +
         std::to_string(created) + ",\"model\":" + json_quote(model) +
         ",\"choices\":[{\"index\":0,\"delta\":" + delta +
         ",\"finish_reason\":" + reason + "}]}";
}

inline std::string format_text_completion_chunk(const std::string& id,
                                                const std::string& model,
                                                long long created,
                                                const std::string& text,
                                                const std::string& finish_reason) {
  const std::string reason =
      finish_reason.empty() ? "null" : json_quote(finish_reason);
  return "{\"id\":" + json_quote(id) +
         ",\"object\":\"text_completion\",\"created\":" +
         std::to_string(created) + ",\"model\":" + json_quote(model) +
         ",\"choices\":[{\"index\":0,\"text\":" + json_quote(text) +
         ",\"logprobs\":null,\"finish_reason\":" + reason + "}]}";
}

inline std::string format_usage_chunk(const std::string& id,
                                      const std::string& model,
                                      long long created, int prompt_tokens,
                                      int completion_tokens) {
  return "{\"id\":" + json_quote(id) +
         ",\"object\":\"chat.completion.chunk\",\"created\":" +
         std::to_string(created) + ",\"model\":" + json_quote(model) +
         ",\"choices\":[],\"usage\":{\"prompt_tokens\":" +
         std::to_string(prompt_tokens) + ",\"completion_tokens\":" +
         std::to_string(completion_tokens) + ",\"total_tokens\":" +
         std::to_string(prompt_tokens + completion_tokens) + "}}";
}

}  // namespace tge::cli
