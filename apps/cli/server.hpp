#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <csignal>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include "chat_protocol.hpp"
#include "http_json.hpp"
#include "tge/models/qwen2.hpp"
#include "tge/models/sampling.hpp"
#include "tge/models/tokenizer.hpp"

namespace tge::cli {

struct HttpServerOptions {
  std::string model_path;
  std::string host = "127.0.0.1";
  int port = 8080;
  std::string alias = "local-model";
  int context = 0;
  int threads = 0;
  int prefill_threads = 0;
  bool kv_half = false;
  bool kv_q8 = false;
  bool eager_vocabulary = true;
  bool kq8 = true;
  bool kq8d = true;
  bool cors = false;
};

struct HttpRequest {
  std::string method;
  std::string target;
  std::string path;
  std::vector<std::pair<std::string, std::string>> headers;
  std::string body;

  std::string header(std::string_view name) const {
    for (const auto& entry : headers) {
      if (entry.first == name) {
        return entry.second;
      }
    }
    return {};
  }
};

/// Tokenizes ChatML messages: template markers with special-token matching on,
/// message content with it off so user text can never forge a turn boundary.
inline std::vector<int> encode_chatml(const tge::models::Tokenizer& tokenizer,
                                      const std::vector<ChatMessage>& messages) {
  std::vector<int> ids;
  auto append = [&](const std::string& text, bool match_special) {
    const std::vector<int> part = tokenizer.encode(text, match_special);
    ids.insert(ids.end(), part.begin(), part.end());
  };
  for (const ChatMessage& message : messages) {
    std::string marker;
    marker.append(kChatmlStart);
    marker.append(message.role);
    marker.push_back('\n');
    append(marker, true);
    append(message.content, false);
    std::string end_marker;
    end_marker.append(kChatmlEnd);
    end_marker.push_back('\n');
    append(end_marker, true);
  }
  std::string generation;
  generation.append(kChatmlStart);
  generation.append("assistant\n");
  append(generation, true);
  return ids;
}

class HttpServer {
 public:
  explicit HttpServer(HttpServerOptions options) : options_(std::move(options)) {}

  static constexpr std::size_t kMaxHeaderBytes = 64 * 1024;
  static constexpr std::size_t kMaxBodyBytes = 16 * 1024 * 1024;

  enum class ReadStatus { Ok, Closed, BadRequest, TooLarge };

  struct Route {
    enum class Kind { Health, Models, Completions, MethodNotAllowed, NotFound };
    Kind kind = Kind::NotFound;
    bool chat = false;
  };

  /// Pure routing decision for one parsed request (OPTIONS is answered before
  /// routing). Extracted so method/path rules are testable without a socket.
  static Route route_request(const std::string& method,
                             const std::string& path) {
    const bool is_completion_path =
        path == "/v1/chat/completions" || path == "/v1/completions" ||
        path == "/chat/completions" || path == "/completions";
    const bool is_model_path = path == "/v1/models" || path == "/models";
    const bool is_health_path = path == "/health";
    Route route;
    if (method == "GET" && is_health_path) {
      route.kind = Route::Kind::Health;
      return route;
    }
    if (method == "GET" && is_model_path) {
      route.kind = Route::Kind::Models;
      return route;
    }
    if ((is_completion_path || is_model_path || is_health_path) &&
        method != (is_completion_path ? "POST" : "GET")) {
      route.kind = Route::Kind::MethodNotAllowed;
      return route;
    }
    if (!is_completion_path) {
      route.kind = Route::Kind::NotFound;
      return route;
    }
    route.kind = Route::Kind::Completions;
    route.chat = path.find("chat") != std::string::npos;
    return route;
  }

  /// Parses a request line and header block (without the terminating blank
  /// line) and validates framing headers. The body is read by `read_request`.
  /// Pure over its inputs so the header rules are testable without sockets.
  static ReadStatus parse_request_head(const std::string& header_block,
                                       HttpRequest& request,
                                       std::size_t& content_length,
                                       std::string& error) {
    const std::size_t line_end = header_block.find("\r\n");
    const std::string request_line =
        line_end == std::string::npos ? header_block
                                      : header_block.substr(0, line_end);
    const std::size_t first_space = request_line.find(' ');
    const std::size_t second_space =
        first_space == std::string::npos
            ? std::string::npos
            : request_line.find(' ', first_space + 1);
    if (first_space == std::string::npos ||
        second_space == std::string::npos) {
      error = "malformed request line";
      return ReadStatus::BadRequest;
    }
    request.method = request_line.substr(0, first_space);
    request.target =
        request_line.substr(first_space + 1, second_space - first_space - 1);
    const std::string version = request_line.substr(second_space + 1);
    if (!version.starts_with("HTTP/")) {
      error = "malformed HTTP version";
      return ReadStatus::BadRequest;
    }
    const std::size_t query = request.target.find('?');
    request.path = query == std::string::npos
                       ? request.target
                       : request.target.substr(0, query);

    std::size_t position =
        line_end == std::string::npos ? header_block.size() : line_end + 2;
    while (position < header_block.size()) {
      const std::size_t next = header_block.find("\r\n", position);
      const std::string line =
          next == std::string::npos
              ? header_block.substr(position)
              : header_block.substr(position, next - position);
      const std::size_t colon = line.find(':');
      if (colon != std::string::npos) {
        request.headers.emplace_back(lower(trim(line.substr(0, colon))),
                                     trim(line.substr(colon + 1)));
      }
      if (next == std::string::npos) {
        break;
      }
      position = next + 2;
    }

    if (!request.header("transfer-encoding").empty()) {
      error = "Transfer-Encoding is not supported; send a Content-Length body";
      return ReadStatus::BadRequest;
    }
    std::string length_text;
    for (const auto& entry : request.headers) {
      if (entry.first != "content-length") {
        continue;
      }
      if (!length_text.empty() && entry.second != length_text) {
        error = "conflicting Content-Length headers";
        return ReadStatus::BadRequest;
      }
      length_text = entry.second;
    }
    content_length = 0;
    if (!length_text.empty()) {
      if (!std::all_of(length_text.begin(), length_text.end(),
                       [](unsigned char ch) { return std::isdigit(ch); })) {
        error = "invalid Content-Length";
        return ReadStatus::BadRequest;
      }
      try {
        content_length = static_cast<std::size_t>(std::stoull(length_text));
      } catch (...) {
        error = "invalid Content-Length";
        return ReadStatus::BadRequest;
      }
      if (content_length > kMaxBodyBytes) {
        error = "request body too large";
        return ReadStatus::TooLarge;
      }
    }
    return ReadStatus::Ok;
  }

  int run() {
    SocketRuntime runtime;
    std::string error;
    if (!runtime.start(error)) {
      std::fprintf(stderr, "serve: %s\n", error.c_str());
      return 1;
    }
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    const auto load_start = std::chrono::steady_clock::now();
    std::unique_ptr<tge::models::Qwen2> model = tge::models::Qwen2::load(
        options_.model_path, error, options_.context, options_.eager_vocabulary,
        options_.kv_half, options_.kv_q8, 1, false, false);
    if (!model) {
      std::fprintf(stderr, "serve: %s\n", error.c_str());
      return 1;
    }
    const auto load_end = std::chrono::steady_clock::now();
    model->set_threads(options_.threads);
    model->set_prefill_threads(options_.prefill_threads);
    model->set_kq8(options_.kq8);
    if (options_.kq8d) {
      model->set_kq8d(true, true, false, true, true, true);
    }
    std::unique_ptr<tge::models::Tokenizer> tokenizer;
    if (options_.eager_vocabulary) {
      tokenizer = tge::models::Tokenizer::from_gguf(model->file(), error);
    } else {
      tokenizer = tge::models::Tokenizer::from_path(options_.model_path, error);
    }
    if (!tokenizer) {
      std::fprintf(stderr, "serve: %s\n", error.c_str());
      return 1;
    }
    model_ = std::move(model);
    tokenizer_ = std::move(tokenizer);

    const SocketHandle listener = open_listener(options_.host, options_.port, error);
    if (listener == kInvalidSocket) {
      std::fprintf(stderr, "serve: %s\n", error.c_str());
      return 1;
    }
    const long long load_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(load_end - load_start)
            .count();
    const std::string display_host = options_.host.find(':') != std::string::npos
                                         ? "[" + options_.host + "]"
                                         : options_.host;
    std::printf(
        "serve    : %s, %d layers, %d dim, vocab %d, context %d (load %lld ms)\n",
        options_.model_path.c_str(), model_->config().block_count,
        model_->config().embedding_length, model_->vocab_size(),
        model_->max_context(), load_ms);
    std::printf("serve    : listening on http://%s:%d/v1 (model %s, alias %s)\n",
                display_host.c_str(), options_.port, options_.alias.c_str(),
                options_.alias.c_str());
    std::fflush(stdout);

    std::atomic<bool> running{true};
    while (running.load()) {
      sockaddr_storage peer{};
#if defined(_WIN32)
      int peer_length = static_cast<int>(sizeof(peer));
#else
      socklen_t peer_length = sizeof(peer);
#endif
      const SocketHandle client =
          accept(listener, reinterpret_cast<sockaddr*>(&peer), &peer_length);
      if (client == kInvalidSocket) {
        // Back off briefly so a persistent accept failure (fd exhaustion,
        // closed listener) cannot spin the CPU at 100%.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        continue;
      }
      configure_client_socket(client);
      if (active_connections_.fetch_add(1, std::memory_order_acq_rel) >=
          kMaxConnections) {
        active_connections_.fetch_sub(1, std::memory_order_relaxed);
        write_error(client, 503, "server busy; retry shortly", "server_error");
        close_socket(client);
        continue;
      }
      try {
        std::thread([this, client]() {
          struct ConnectionGuard {
            std::atomic<int>& count;
            ~ConnectionGuard() {
              count.fetch_sub(1, std::memory_order_relaxed);
            }
          } guard{active_connections_};
          try {
            handle_connection(client);
          } catch (...) {
            // A detached worker must not terminate the server.
          }
          close_socket(client);
        }).detach();
      } catch (...) {
        active_connections_.fetch_sub(1, std::memory_order_relaxed);
        close_socket(client);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    }
    close_socket(listener);
    return 0;
  }

 private:
#if defined(_WIN32)
  using SocketHandle = SOCKET;
  static constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
  static void close_socket(SocketHandle handle) { closesocket(handle); }
#else
  using SocketHandle = int;
  static constexpr SocketHandle kInvalidSocket = -1;
  static void close_socket(SocketHandle handle) { ::close(handle); }
#endif

  class SocketRuntime {
   public:
    bool start(std::string& error) {
#if defined(_WIN32)
      WSADATA data{};
      if (WSAStartup(MAKEWORD(2, 2), &data) != 0) {
        error = "WSAStartup failed";
        return false;
      }
      (void)error;
#else
      (void)error;
#endif
      return true;
    }
    ~SocketRuntime() {
#if defined(_WIN32)
      WSACleanup();
#endif
    }
  };

  static bool set_reuseaddr(SocketHandle handle) {
    int yes = 1;
#if defined(_WIN32)
    // SO_EXCLUSIVEADDRUSE stops another process from binding over the live
    // listener on Windows; SO_REUSEADDR would permit a port hijack.
    return setsockopt(handle, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                      reinterpret_cast<const char*>(&yes), sizeof(yes)) == 0;
#else
    return setsockopt(handle, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes)) == 0;
#endif
  }

  static void configure_client_socket(SocketHandle handle) {
    int yes = 1;
#if defined(_WIN32)
    setsockopt(handle, IPPROTO_TCP, TCP_NODELAY,
               reinterpret_cast<const char*>(&yes), sizeof(yes));
    DWORD recv_timeout = 30000;
    setsockopt(handle, SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char*>(&recv_timeout), sizeof(recv_timeout));
    DWORD send_timeout = 30000;
    setsockopt(handle, SOL_SOCKET, SO_SNDTIMEO,
               reinterpret_cast<const char*>(&send_timeout), sizeof(send_timeout));
#else
    setsockopt(handle, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    timeval timeout{};
    timeout.tv_sec = 30;
    setsockopt(handle, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(handle, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
#endif
  }

  static SocketHandle open_listener(const std::string& host, int port,
                                    std::string& error) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* result = nullptr;
    const std::string service = std::to_string(port);
    const int rc = getaddrinfo(host.empty() ? nullptr : host.c_str(),
                               service.c_str(), &hints, &result);
    if (rc != 0) {
      const char* reason = gai_strerror(rc);
      error = "invalid host '" + host + "': " + (reason ? reason : "getaddrinfo failed");
      return kInvalidSocket;
    }
    for (addrinfo* entry = result; entry != nullptr; entry = entry->ai_next) {
      const SocketHandle handle =
          socket(entry->ai_family, entry->ai_socktype, entry->ai_protocol);
      if (handle == kInvalidSocket) {
        continue;
      }
      set_reuseaddr(handle);
      if (bind(handle, entry->ai_addr, static_cast<socklen_t>(entry->ai_addrlen)) == 0 &&
          listen(handle, 16) == 0) {
        freeaddrinfo(result);
        return handle;
      }
      close_socket(handle);
    }
    freeaddrinfo(result);
    error = "could not bind " + host + ":" + service;
    return kInvalidSocket;
  }

  static bool send_all(SocketHandle handle, const char* data, std::size_t size) {
    std::size_t sent = 0;
    while (sent < size) {
#if defined(_WIN32)
      const int flags = 0;
#else
      const int flags = MSG_NOSIGNAL;
#endif
      const int chunk = send(handle, data + sent,
                             static_cast<int>(std::min<std::size_t>(
                                 size - sent, 1U << 20U)),
                             flags);
      if (chunk <= 0) {
        return false;
      }
      sent += static_cast<std::size_t>(chunk);
    }
    return true;
  }

  static bool send_all(SocketHandle handle, const std::string& data) {
    return send_all(handle, data.data(), data.size());
  }

  static std::string lower(std::string value) {
    for (char& ch : value) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return value;
  }

  static std::string trim(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && (text[begin] == ' ' || text[begin] == '\t')) {
      ++begin;
    }
    std::size_t end = text.size();
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t')) {
      --end;
    }
    return std::string(text.substr(begin, end - begin));
  }

  static ReadStatus read_request(SocketHandle handle, HttpRequest& request,
                                 std::string& error) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    std::string buffer;
    buffer.reserve(8192);
    char scratch[8192];
    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
      const int got = recv(handle, scratch, sizeof(scratch), 0);
      if (got <= 0) {
        if (buffer.empty()) {
          return ReadStatus::Closed;
        }
        error = "incomplete request headers";
        return ReadStatus::BadRequest;
      }
      buffer.append(scratch, static_cast<std::size_t>(got));
      header_end = buffer.find("\r\n\r\n");
      if (header_end == std::string::npos && buffer.size() > kMaxHeaderBytes) {
        error = "request headers too large";
        return ReadStatus::TooLarge;
      }
      if (std::chrono::steady_clock::now() > deadline) {
        error = "request timed out";
        return ReadStatus::BadRequest;
      }
    }
    const std::string header_block = buffer.substr(0, header_end);
    std::string body = buffer.substr(header_end + 4);
    std::size_t content_length = 0;
    const ReadStatus head_status =
        parse_request_head(header_block, request, content_length, error);
    if (head_status != ReadStatus::Ok) {
      return head_status;
    }
    const std::string expect = lower(request.header("expect"));
    if (!expect.empty() && expect.find("100-continue") != std::string::npos) {
      send_all(handle, "HTTP/1.1 100 Continue\r\n\r\n");
    }
    while (body.size() < content_length) {
      const int got = recv(handle, scratch, sizeof(scratch), 0);
      if (got <= 0) {
        error = "incomplete request body";
        return ReadStatus::BadRequest;
      }
      body.append(scratch, static_cast<std::size_t>(got));
      if (std::chrono::steady_clock::now() > deadline) {
        error = "request timed out";
        return ReadStatus::BadRequest;
      }
    }
    if (body.size() > content_length) {
      body.resize(content_length);
    }
    request.body = std::move(body);
    return ReadStatus::Ok;
  }

  static std::string status_text(int status) {
    switch (status) {
      case 200:
        return "OK";
      case 204:
        return "No Content";
      case 400:
        return "Bad Request";
      case 404:
        return "Not Found";
      case 405:
        return "Method Not Allowed";
      case 413:
        return "Payload Too Large";
      case 499:
        return "Client Closed Request";
      case 500:
        return "Internal Server Error";
      case 503:
        return "Service Unavailable";
      default:
        return "Error";
    }
  }

  std::string common_headers() const {
    if (!options_.cors) {
      return {};
    }
    return "Access-Control-Allow-Origin: *\r\n"
           "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
  }

  bool write_json(SocketHandle handle, int status, const std::string& body) {
    std::string response = "HTTP/1.1 " + std::to_string(status) + " " +
                           status_text(status) + "\r\n";
    response += "Content-Type: application/json\r\n";
    response += common_headers();
    response += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    response += "Connection: close\r\n\r\n";
    response += body;
    return send_all(handle, response);
  }

  bool write_error(SocketHandle handle, int status, const std::string& message,
                   const std::string& type = "invalid_request_error") {
    return write_json(handle, status, format_error_json(message, type));
  }

  struct GenerationResult {
    bool ok = true;
    int status = 200;
    std::string error_type;
    std::string error_message;
    std::string text;
    std::string finish_reason;
    int prompt_tokens = 0;
    int completion_tokens = 0;
  };

  static std::string prompt_rejection(const std::vector<int>& prompt_tokens,
                                      int max_context) {
    if (prompt_tokens.empty()) {
      return "prompt produced no tokens";
    }
    if (static_cast<int>(prompt_tokens.size()) >= max_context) {
      return "prompt is longer than the context window (" +
             std::to_string(prompt_tokens.size()) + " tokens, max " +
             std::to_string(max_context) + ")";
    }
    return {};
  }

  GenerationResult generate(const GenerationRequest& request,
                            const std::vector<int>& prompt_tokens,
                            const std::function<bool(const std::string&)>& on_delta) {
    GenerationResult result;
    result.prompt_tokens = static_cast<int>(prompt_tokens.size());
    const int vocab = model_->vocab_size();
    const int max_context = model_->max_context();
    const std::string rejection = prompt_rejection(prompt_tokens, max_context);
    if (!rejection.empty()) {
      result.ok = false;
      result.status = 400;
      result.error_type = "invalid_request_error";
      result.error_message = rejection;
      return result;
    }
    const int max_new = std::min(request.max_tokens,
                                 max_context - static_cast<int>(prompt_tokens.size()));

    // The model owns one KV cache; brand-new KV slots cannot run concurrently.
    std::lock_guard<std::mutex> lock(model_mutex_);
    model_->reset_cache();
    const float* logits = model_->prefill(prompt_tokens.data(),
                                          static_cast<int>(prompt_tokens.size()), 0);
    int position = static_cast<int>(prompt_tokens.size());
    std::vector<int> history = prompt_tokens;
    std::vector<int> generated;
    std::vector<float> scores;
    std::vector<int> order;
    std::uint32_t random_state =
        request.sampling.seed != 0 ? request.sampling.seed : 0x9E3779B9u;
    const auto& config = model_->config();
    std::size_t max_stop_len = 0;
    for (const std::string& stop : request.stop) {
      max_stop_len = std::max(max_stop_len, stop.size());
    }
    // Streaming holds back the longest possible partial stop sequence so a
    // stop match can never leak bytes that were already emitted.
    const std::size_t holdback =
        request.stream && max_stop_len > 0 ? max_stop_len - 1 : 0;
    std::string current;
    std::size_t emitted = 0;
    std::string finish_reason = "length";
    bool aborted = false;
    const auto emit_until = [&](std::size_t target) -> bool {
      if (target <= emitted) {
        return true;
      }
      const std::string delta = current.substr(emitted, target - emitted);
      if (!on_delta(delta)) {
        return false;
      }
      emitted = target;
      return true;
    };

    for (int step = 0; step < max_new; ++step) {
      const int token = tge::models::sample_token(
          logits, vocab, request.sampling, history.data(),
          static_cast<int>(history.size()), scores, order, random_state);
      if (config.is_end_token(token)) {
        finish_reason = "stop";
        break;
      }
      generated.push_back(token);
      history.push_back(token);
      const std::string full = tokenizer_->decode(generated);
      bool hit_stop = false;
      std::size_t cut = std::string::npos;
      for (const std::string& stop : request.stop) {
        const std::size_t found = full.find(stop);
        if (found != std::string::npos && (cut == std::string::npos || found < cut)) {
          cut = found;
          hit_stop = true;
        }
      }
      current = hit_stop ? full.substr(0, cut) : full;
      if (current.size() < emitted) {
        emitted = current.size();
      }
      const std::size_t safe_emit =
          hit_stop ? current.size()
                   : (current.size() > holdback ? current.size() - holdback : 0);
      if (!emit_until(safe_emit)) {
        aborted = true;
        break;
      }
      if (hit_stop) {
        finish_reason = "stop";
        break;
      }
      if (step + 1 < max_new) {
        logits = model_->forward(token, position);
        ++position;
      }
    }
    if (!aborted && !emit_until(current.size())) {
      aborted = true;
    }
    if (aborted) {
      result.ok = false;
      result.status = 499;
      result.error_message = "client disconnected";
      return result;
    }
    result.text = current;
    result.finish_reason = finish_reason;
    result.completion_tokens = static_cast<int>(generated.size());
    return result;
  }

  void log_request(const HttpRequest& request, int status,
                   const std::string& note) {
    std::lock_guard<std::mutex> lock(log_mutex_);
    std::printf("serve    : %s %s -> %d%s\n", request.method.c_str(),
                request.path.c_str(), status,
                note.empty() ? "" : (" " + note).c_str());
    std::fflush(stdout);
  }

  void handle_connection(SocketHandle handle) {
    HttpRequest request;
    std::string error;
    const ReadStatus status = read_request(handle, request, error);
    if (status == ReadStatus::Closed) {
      return;
    }
    if (status != ReadStatus::Ok) {
      write_error(handle, status == ReadStatus::TooLarge ? 413 : 400, error);
      return;
    }
    const auto started = std::chrono::steady_clock::now();
    if (request.method == "OPTIONS") {
      std::string response = "HTTP/1.1 204 No Content\r\n";
      response += common_headers();
      response += "Content-Length: 0\r\nConnection: close\r\n\r\n";
      send_all(handle, response);
      return;
    }
    const long long now_seconds = static_cast<long long>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    const Route route = route_request(request.method, request.path);
    if (route.kind == Route::Kind::Health) {
      write_json(handle, 200, format_health_json());
      log_request(request, 200, "");
      return;
    }
    if (route.kind == Route::Kind::Models) {
      write_json(handle, 200, format_models_json(options_.alias, now_seconds));
      log_request(request, 200, "");
      return;
    }
    if (route.kind == Route::Kind::MethodNotAllowed) {
      write_error(handle, 405, "method not allowed", "invalid_request_error");
      log_request(request, 405, "");
      return;
    }
    if (route.kind == Route::Kind::NotFound) {
      write_error(handle, 404, "unknown endpoint: " + request.path,
                  "invalid_request_error");
      log_request(request, 404, "");
      return;
    }
    const bool chat = route.chat;
    JsonValue root;
    if (!parse_json(request.body, root, error)) {
      write_error(handle, 400, "invalid JSON body: " + error);
      log_request(request, 400, "");
      return;
    }
    GenerationRequest generation_request;
    if (!parse_generation_request(root, chat, generation_request, error)) {
      write_error(handle, 400, error);
      log_request(request, 400, "");
      return;
    }
    std::vector<int> prompt_tokens;
    if (chat) {
      prompt_tokens = encode_chatml(*tokenizer_, generation_request.messages);
    } else {
      prompt_tokens = tokenizer_->encode(generation_request.prompt, false);
    }
    const std::string rejection =
        prompt_rejection(prompt_tokens, model_->max_context());
    if (!rejection.empty()) {
      write_error(handle, 400, rejection, "invalid_request_error");
      log_request(request, 400, "");
      return;
    }
    const std::string id = (chat ? "chatcmpl-" : "cmpl-") +
                           std::to_string(now_seconds) + "-" +
                           std::to_string(++request_counter_);

    const std::string& model_name = options_.alias;

    if (!generation_request.stream) {
      const GenerationResult result =
          generate(generation_request, prompt_tokens, [](const std::string&) { return true; });
      if (!result.ok) {
        write_error(handle, result.status, result.error_message,
                    result.error_type.empty() ? "server_error" : result.error_type);
        log_request(request, result.status, "");
        return;
      }
      const std::string body =
          chat ? format_completion_json(id, model_name, now_seconds, result.text,
                                        result.finish_reason, result.prompt_tokens,
                                        result.completion_tokens)
               : format_text_completion_json(id, model_name, now_seconds, result.text,
                                             result.finish_reason, result.prompt_tokens,
                                             result.completion_tokens);
      write_json(handle, 200, body);
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
              .count();
      log_request(request, 200,
                  "prompt=" + std::to_string(result.prompt_tokens) +
                      " tokens=" + std::to_string(result.completion_tokens) +
                      " " + std::to_string(seconds).substr(0, 4) + "s");
      return;
    }

    std::string header = "HTTP/1.1 200 OK\r\n";
    header += "Content-Type: text/event-stream\r\n";
    header += "Cache-Control: no-cache\r\n";
    header += common_headers();
    header += "Connection: close\r\n\r\n";
    if (!send_all(handle, header)) {
      return;
    }
    bool first_chunk = true;
    const auto send_chunk = [&](const std::string& delta, const std::string& reason) -> bool {
      const std::string body =
          chat ? format_completion_chunk(id, model_name, now_seconds, delta, first_chunk, reason)
               : format_text_completion_chunk(id, model_name, now_seconds, delta, reason);
      first_chunk = false;
      return send_all(handle, "data: " + body + "\n\n");
    };
    GenerationResult result = generate(
        generation_request, prompt_tokens,
        [&](const std::string& delta) { return send_chunk(delta, ""); });
    if (!result.ok) {
      // Headers are already out; emit an SSE error event and close.
      const std::string error_type =
          result.error_type.empty() ? "server_error" : result.error_type;
      send_all(handle,
               "data: " + format_error_json(result.error_message, error_type) +
                   "\n\n");
      log_request(request, result.status, "");
      return;
    }
    send_chunk("", result.finish_reason);
    if (generation_request.include_usage) {
      const std::string usage_body =
          format_usage_chunk(id, model_name, now_seconds, result.prompt_tokens,
                             result.completion_tokens);
      send_all(handle, "data: " + usage_body + "\n\n");
    }
    send_all(handle, "data: [DONE]\n\n");
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    log_request(request, 200,
                "stream prompt=" + std::to_string(result.prompt_tokens) +
                    " tokens=" + std::to_string(result.completion_tokens) + " " +
                    std::to_string(seconds).substr(0, 4) + "s");
  }

  HttpServerOptions options_;
  std::unique_ptr<tge::models::Qwen2> model_;
  std::unique_ptr<tge::models::Tokenizer> tokenizer_;
  mutable std::mutex log_mutex_;
  std::mutex model_mutex_;
  std::atomic<std::uint64_t> request_counter_{0};
  static constexpr int kMaxConnections = 64;
  std::atomic<int> active_connections_{0};
};

inline int run_http_server(HttpServerOptions options) {
  HttpServer server(std::move(options));
  return server.run();
}

}  // namespace tge::cli
