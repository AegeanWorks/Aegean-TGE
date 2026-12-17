#include <string>
#include <vector>

#include "chat_protocol.hpp"
#include "harness.hpp"
#include "http_json.hpp"

using tge::cli::build_chatml_prompt;
using tge::cli::ChatMessage;
using tge::cli::format_completion_chunk;
using tge::cli::format_completion_json;
using tge::cli::format_error_json;
using tge::cli::format_health_json;
using tge::cli::format_models_json;
using tge::cli::format_text_completion_json;
using tge::cli::format_usage_chunk;
using tge::cli::GenerationRequest;
using tge::cli::json_quote;
using tge::cli::JsonValue;
using tge::cli::parse_generation_request;
using tge::cli::parse_json;

TGE_TEST(json_parses_objects_arrays_and_escapes) {
  JsonValue root;
  std::string error;
  const bool ok = parse_json(
      "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\\n\\u00e9\"}],"
      "\"max_tokens\":32,\"stream\":true,\"stop\":[\"x\",\"y\"],\"temperature\":0.5}",
      root, error);
  TGE_REQUIRE(ok);
  TGE_CHECK(root.is_object());
  TGE_CHECK(root.find("model") != nullptr);
  TGE_CHECK(root.find("model")->is_string());
  TGE_CHECK(root.find("model")->string == "m");
  const JsonValue* messages = root.find("messages");
  TGE_REQUIRE(messages != nullptr && messages->is_array() && messages->array.size() == 1);
  const JsonValue* content = messages->array[0].find("content");
  TGE_REQUIRE(content != nullptr && content->is_string());
  TGE_CHECK(content->string == "hi\n\xC3\xA9");
  TGE_CHECK(root.find("stream")->boolean);
  TGE_CHECK(root.find("max_tokens")->number == 32.0);
  TGE_CHECK(root.find("temperature")->number == 0.5);
}

TGE_TEST(json_rejects_malformed_input) {
  JsonValue root;
  std::string error;
  TGE_CHECK(!parse_json("", root, error));
  TGE_CHECK(!parse_json("{\"a\":}", root, error));
  TGE_CHECK(!parse_json("{\"a\":1} trailing", root, error));
  TGE_CHECK(!parse_json("[1,2", root, error));
  TGE_CHECK(!parse_json("{\"a\":01}", root, error));
  TGE_CHECK(!parse_json("\"unterminated", root, error));
  TGE_CHECK(!parse_json("{\"a\":\"\\ud800\"}", root, error));
}

TGE_TEST(json_quote_escapes_control_characters) {
  const std::string quoted = json_quote("a\"b\\c\n\t\x01");
  TGE_CHECK(quoted == "\"a\\\"b\\\\c\\n\\t\\u0001\"");
  JsonValue parsed;
  std::string error;
  TGE_REQUIRE(parse_json(quoted, parsed, error));
  TGE_CHECK(parsed.is_string());
  TGE_CHECK(parsed.string == "a\"b\\c\n\t\x01");
}

TGE_TEST(chatml_prompt_matches_qwen_template) {
  const std::vector<ChatMessage> messages = {
      {"system", "Be brief."},
      {"user", "2+2?"},
  };
  const std::string prompt = build_chatml_prompt(messages);
  TGE_CHECK(prompt ==
            "<|im_start|>system\nBe brief.<|im_end|>\n"
            "<|im_start|>user\n2+2?<|im_end|>\n"
            "<|im_start|>assistant\n");
}

TGE_TEST(generation_request_parses_chat_and_completions) {
  JsonValue root;
  std::string error;
  TGE_REQUIRE(parse_json(
      R"({"messages":[{"role":"user","content":[{"type":"text","text":"hello "},{"type":"image_url","image_url":{}},{"type":"text","text":"world"}]}],)"
      R"("max_tokens":48,"temperature":0.2,"top_k":40,"stop":"END","seed":7})",
      root, error));
  GenerationRequest request;
  TGE_REQUIRE(parse_generation_request(root, true, request, error));
  TGE_CHECK(request.messages.size() == 1);
  TGE_CHECK(request.messages[0].content == "hello world");
  TGE_CHECK(request.max_tokens == 48);
  TGE_CHECK(request.sampling.temperature == 0.2F);
  TGE_CHECK(request.sampling.top_k == 40);
  TGE_CHECK(request.stop.size() == 1 && request.stop[0] == "END");
  TGE_CHECK(request.sampling.seed == 7);

  TGE_REQUIRE(parse_json(R"({"prompt":"Once","max_completion_tokens":12,"stream":true})",
                         root, error));
  GenerationRequest completion;
  TGE_REQUIRE(parse_generation_request(root, false, completion, error));
  TGE_CHECK(completion.prompt == "Once");
  TGE_CHECK(completion.max_tokens == 12);
  TGE_CHECK(completion.stream);
}

TGE_TEST(generation_request_rejects_bad_fields) {
  JsonValue root;
  std::string error;
  GenerationRequest request;
  TGE_REQUIRE(parse_json(R"({"messages":[]})", root, error));
  TGE_CHECK(!parse_generation_request(root, true, request, error));
  TGE_REQUIRE(parse_json(R"({"messages":[{"role":" hacker","content":"x"}]})", root, error));
  TGE_CHECK(!parse_generation_request(root, true, request, error));
  TGE_REQUIRE(parse_json(R"({"messages":[{"role":"user","content":"x"}],"temperature":5})",
                         root, error));
  TGE_CHECK(!parse_generation_request(root, true, request, error));
  TGE_REQUIRE(parse_json(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":1.5})",
                         root, error));
  TGE_CHECK(!parse_generation_request(root, true, request, error));
  TGE_REQUIRE(parse_json(R"({"prompt":""})", root, error));
  TGE_CHECK(!parse_generation_request(root, false, request, error));
  TGE_REQUIRE(parse_json(R"({"prompt":"x","stop":["a","b","c","d","e"]})", root, error));
  TGE_CHECK(!parse_generation_request(root, false, request, error));
  TGE_REQUIRE(parse_json(R"({"messages":[{"role":"user","content":"x"}],"n":2})", root, error));
  TGE_CHECK(!parse_generation_request(root, true, request, error));
  TGE_REQUIRE(parse_json(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":0})", root, error));
  TGE_CHECK(!parse_generation_request(root, true, request, error));
  TGE_REQUIRE(parse_json(R"({"messages":[{"role":"user","content":"x"}],"stream":true,"stream_options":{"include_usage":true}})", root, error));
  TGE_REQUIRE(parse_generation_request(root, true, request, error));
  TGE_CHECK(request.stream && request.include_usage);
  TGE_REQUIRE(parse_json(R"({"messages":[{"role":"user","content":"x"}],"seed":4294967296})", root, error));
  TGE_REQUIRE(parse_generation_request(root, true, request, error));
  TGE_CHECK(request.sampling.seed == 0U);
  TGE_REQUIRE(parse_json(R"({"messages":[{"role":"user","content":"x"}],"seed":-1})", root, error));
  TGE_CHECK(!parse_generation_request(root, true, request, error));
}

TGE_TEST(protocol_responses_are_valid_json) {
  JsonValue parsed;
  std::string error;
  TGE_REQUIRE(parse_json(format_health_json(), parsed, error));
  TGE_CHECK(parsed.find("status") != nullptr);
  TGE_CHECK(parsed.find("status")->string == "ok");

  TGE_REQUIRE(parse_json(format_models_json("local-model", 1700000000), parsed, error));
  const JsonValue* data = parsed.find("data");
  TGE_REQUIRE(data != nullptr && data->is_array() && data->array.size() == 1);
  TGE_CHECK(data->array[0].find("id")->string == "local-model");

  TGE_REQUIRE(parse_json(
      format_completion_json("chatcmpl-1", "local-model", 1700000000, "hi \"there\"",
                             "stop", 5, 2),
      parsed, error));
  const JsonValue* choices = parsed.find("choices");
  TGE_REQUIRE(choices != nullptr && choices->array.size() == 1);
  TGE_CHECK(choices->array[0].find("message")->find("content")->string == "hi \"there\"");
  TGE_CHECK(parsed.find("usage")->find("total_tokens")->number == 7.0);

  TGE_REQUIRE(parse_json(
      format_text_completion_json("cmpl-1", "local-model", 1700000000, "abc", "length",
                                  3, 2),
      parsed, error));
  TGE_CHECK(parsed.find("choices")->array[0].find("finish_reason")->string == "length");

  TGE_REQUIRE(parse_json(
      format_completion_chunk("chatcmpl-1", "local-model", 1700000000, "hi", true, ""),
      parsed, error));
  const JsonValue* delta = parsed.find("choices")->array[0].find("delta");
  TGE_CHECK(delta->find("role")->string == "assistant");
  TGE_CHECK(delta->find("content")->string == "hi");
  TGE_CHECK(parsed.find("choices")->array[0].find("finish_reason")->is_null());

  TGE_REQUIRE(parse_json(format_error_json("bad request", "invalid_request_error"),
                         parsed, error));
  TGE_CHECK(parsed.find("error")->find("message")->string == "bad request");

  TGE_REQUIRE(parse_json(format_usage_chunk("chatcmpl-1", "local-model", 1700000000, 5, 2),
                         parsed, error));
  TGE_CHECK(parsed.find("choices") != nullptr && parsed.find("choices")->is_array() &&
            parsed.find("choices")->array.empty());
  TGE_CHECK(parsed.find("usage")->find("total_tokens")->number == 7.0);
}
