#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "harness.hpp"
#include "tge/models/gguf.hpp"
#include "tge/models/qwen2.hpp"
#include "tge/models/tokenizer.hpp"

namespace {

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (int index = 0; index < 4; ++index) {
    out.push_back(static_cast<std::uint8_t>(value >> (8 * index)));
  }
}

void put_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
  for (int index = 0; index < 8; ++index) {
    out.push_back(static_cast<std::uint8_t>(value >> (8 * index)));
  }
}

void put_string(std::vector<std::uint8_t>& out, const std::string& text) {
  put_u64(out, text.size());
  out.insert(out.end(), text.begin(), text.end());
}

/// Writes bytes to a uniquely named file in the system temp directory and
/// removes it on destruction, so a failing assertion cannot leave litter.
/// The counter suffix keeps parallel runs (two tge_tests sharing TMPDIR)
/// from truncating each other's fixtures.
class TempFile {
 public:
  TempFile(const std::vector<std::uint8_t>& bytes, const char* name) {
    static std::atomic<int> counter{0};
    path_ = std::filesystem::temp_directory_path() /
            (std::string(name) + "." +
             std::to_string(counter.fetch_add(1, std::memory_order_relaxed)));
    std::ofstream stream(path_, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
  }
  ~TempFile() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }

  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;

  std::string path() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

/// Minimal valid file: three metadata keys and one Q8_0 tensor of 32x2.
std::vector<std::uint8_t> build_model() {
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);  // "GGUF"
  put_u32(out, 3);
  put_u64(out, 1);  // tensors
  put_u64(out, 3);  // metadata entries

  put_string(out, "general.architecture");
  put_u32(out, 8);  // string
  put_string(out, "test");

  put_string(out, "test.block_count");
  put_u32(out, 4);  // u32
  put_u32(out, 4);

  put_string(out, "general.alignment");
  put_u32(out, 4);
  put_u32(out, 32);

  put_string(out, "w");
  put_u32(out, 2);   // rank
  put_u64(out, 32);  // ne0
  put_u64(out, 2);   // ne1
  put_u32(out, 8);   // Q8_0
  put_u64(out, 0);   // offset

  while (out.size() % 32 != 0) {
    out.push_back(0);
  }
  for (int index = 0; index < 68; ++index) {  // 2 rows x 34 bytes
    out.push_back(static_cast<std::uint8_t>(index));
  }
  return out;
}

bool open_throws(const std::vector<std::uint8_t>& bytes, const char* name) {
  const TempFile temp(bytes, name);
  try {
    const tge::gguf::File file = tge::gguf::File::open(temp.path());
    (void)file;
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

}  // namespace

TGE_TEST(gguf_parses_a_minimal_file) {
  const TempFile temp(build_model(), "tge_gguf_ok.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());

  TGE_CHECK(file.version() == 3);
  TGE_CHECK(file.alignment() == 32);
  TGE_CHECK(file.metadata().size() == 3);
  TGE_CHECK(file.get_string("general.architecture", "") == "test");
  TGE_CHECK(file.get_u64("test.block_count", 0) == 4);

  TGE_REQUIRE(file.tensors().size() == 1);
  const tge::gguf::TensorInfo* info = file.tensor("w");
  TGE_REQUIRE(info != nullptr);
  TGE_CHECK(info->shape.size() == 2);
  TGE_CHECK(info->shape[0] == 32);
  TGE_CHECK(info->shape[1] == 2);
  TGE_CHECK(info->type == tge::gguf::TensorType::Q8_0);
  TGE_CHECK(info->elements == 64);
  TGE_CHECK(info->bytes == 68);
  TGE_CHECK(file.tensor_data(*info) != nullptr);
}

TGE_TEST(gguf_rejects_a_bad_magic) {
  std::vector<std::uint8_t> bytes = build_model();
  bytes[0] = 'X';
  TGE_CHECK(open_throws(bytes, "tge_gguf_magic.gguf"));
}

TGE_TEST(gguf_rejects_a_truncated_file) {
  std::vector<std::uint8_t> bytes = build_model();
  bytes.resize(bytes.size() - 10);
  TGE_CHECK(open_throws(bytes, "tge_gguf_trunc.gguf"));
}

TGE_TEST(gguf_rejects_an_implausible_array_length) {
  // A corrupt length field must be rejected before anything is allocated for
  // it, not discovered when the first element read runs off the end.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 1);  // metadata entries
  put_string(out, "x");
  put_u32(out, 9);  // array
  put_u32(out, 0);  // u8 elements
  put_u64(out, 1000000000ull);
  TGE_CHECK(open_throws(out, "tge_gguf_array.gguf"));
}

TGE_TEST(gguf_rejects_an_unsupported_version) {
  std::vector<std::uint8_t> bytes = build_model();
  bytes[4] = 99;  // version low byte
  TGE_CHECK(open_throws(bytes, "tge_gguf_version.gguf"));
}

TGE_TEST(tokenizer_encodes_with_merges) {
  // A miniature byte-level vocabulary: the characters of "hello", the bang, and
  // one merged piece built by four rules.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 2);  // metadata entries

  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, 6);
  for (const char* piece : {"h", "e", "l", "o", "!", "hello"}) {
    put_string(out, piece);
  }

  put_string(out, "tokenizer.ggml.merges");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, 4);
  for (const char* rule : {"h e", "he l", "hel l", "hell o"}) {
    put_string(out, rule);
  }

  const TempFile temp(out, "tge_gguf_merges.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());

  std::string error;
  const std::unique_ptr<tge::models::Tokenizer> tokenizer =
      tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);

  // The merge chain must collapse "hello" to the single learned piece, and the
  // splitter must keep "!" as its own token.
  const std::vector<int> hello = tokenizer->encode("hello");
  TGE_REQUIRE(hello.size() == 1);
  TGE_CHECK(hello[0] == 5);

  const std::vector<int> shouted = tokenizer->encode("hello!");
  TGE_REQUIRE(shouted.size() == 2);
  TGE_CHECK(shouted[0] == 5);
  TGE_CHECK(shouted[1] == 4);

  // "?" has no vocabulary entry: the encoder must fail loudly instead of
  // silently returning the "hello" prefix as if that were the whole text.
  bool threw = false;
  try {
    (void)tokenizer->encode("hello?");
  } catch (...) {
    threw = true;
  }
  TGE_CHECK(threw);
}

TGE_TEST(tokenizer_heap_merge_matches_the_scan) {
  // The heap encoder must reproduce the old rescan exactly, including its
  // leftmost-first tie break, across the heap/scan threshold (32 symbols).
  // Pieces and merges form a ladder: a+a, aa+aa, ... up to a 64-run.
  std::vector<std::string> pieces = {"a", "b", "aa", "aaaa"};
  for (int length : {8, 16, 32, 64}) {
    pieces.push_back(std::string(static_cast<std::size_t>(length), 'a'));
  }
  std::vector<std::string> merges = {"a a", "aa aa", "aaaa aaaa",
                                     "aaaaaaaa aaaaaaaa",
                                     std::string(16, 'a') + " " + std::string(16, 'a'),
                                     std::string(32, 'a') + " " + std::string(32, 'a')};
  std::map<std::string, int> vocab;
  for (std::size_t index = 0; index < pieces.size(); ++index) {
    vocab[pieces[index]] = static_cast<int>(index);
  }
  std::map<std::string, int> merge_rank;
  for (std::size_t index = 0; index < merges.size(); ++index) {
    merge_rank[merges[index]] = static_cast<int>(index);
  }
  // Reference: the historical vector-of-strings scan, fallback included.
  const auto reference_bpe = [&](const std::string& text) {
    std::vector<std::string> symbols;
    for (const char raw : text) {
      symbols.emplace_back(1, raw);
    }
    while (symbols.size() > 1) {
      int best_rank = std::numeric_limits<int>::max();
      std::size_t best_index = 0;
      for (std::size_t index = 0; index + 1 < symbols.size(); ++index) {
        const auto found = merge_rank.find(symbols[index] + " " + symbols[index + 1]);
        if (found != merge_rank.end() && found->second < best_rank) {
          best_rank = found->second;
          best_index = index;
        }
      }
      if (best_rank == std::numeric_limits<int>::max()) {
        break;
      }
      symbols[best_index] += symbols[best_index + 1];
      symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_index) + 1);
    }
    std::vector<int> ids;
    for (const std::string& symbol : symbols) {
      const auto found = vocab.find(symbol);
      if (found != vocab.end()) {
        ids.push_back(found->second);
        continue;
      }
      for (const char raw : symbol) {
        ids.push_back(vocab.at(std::string(1, raw)));
      }
    }
    return ids;
  };

  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 2);  // metadata entries
  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, static_cast<std::uint64_t>(pieces.size()));
  for (const std::string& piece : pieces) {
    put_string(out, piece);
  }
  put_string(out, "tokenizer.ggml.merges");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, static_cast<std::uint64_t>(merges.size()));
  for (const std::string& rule : merges) {
    put_string(out, rule);
  }

  const TempFile temp(out, "tge_gguf_heap_merges.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const std::unique_ptr<tge::models::Tokenizer> tokenizer =
      tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);

  for (int length = 1; length <= 128; ++length) {
    const std::string a_run(static_cast<std::size_t>(length), 'a');
    const std::string b_run(static_cast<std::size_t>(length), 'b');
    TGE_CHECK(tokenizer->encode(a_run) == reference_bpe(a_run));
    TGE_CHECK(tokenizer->encode(b_run) == reference_bpe(b_run));
  }
}

TGE_TEST(tokenizer_state_cache_round_trips) {
  // Exercises the opt-in state sidecar end to end: a cold from_path writes it,
  // a warm from_path restores it, and both must behave exactly like the
  // in-memory tokenizer. Control tokens, merge ranks and the byte alphabet are
  // all non-trivial here so every serialized region is compared. A truncated
  // sidecar must rebuild silently instead of yielding a half-restored object.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 3);  // metadata entries
  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, 9);
  for (const char* piece :
       {"h", "e", "l", "o", "!", "hello", "u", "s", "use"}) {
    put_string(out, piece);
  }
  put_string(out, "tokenizer.ggml.merges");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, 6);
  for (const char* rule :
       {"h e", "he l", "hel l", "hell o", "u s", "us e"}) {
    put_string(out, rule);
  }
  put_string(out, "tokenizer.ggml.token_type");
  put_u32(out, 9);
  put_u32(out, 5);
  put_u64(out, 9);
  for (const std::uint32_t type :
       {1u, 1u, 1u, 1u, 1u, 3u, 1u, 1u, 1u}) {
    put_u32(out, type);
  }

  const TempFile temp(out, "tge_gguf_state_cache.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const std::unique_ptr<tge::models::Tokenizer> reference =
      tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(reference != nullptr);
  const std::vector<int> control_ids = reference->encode("hello!");
  const std::vector<int> merge_ids = reference->encode("use");
  TGE_REQUIRE(control_ids.size() == 2);
  TGE_REQUIRE(merge_ids.size() == 1);
  TGE_CHECK(control_ids[0] == 5);
  TGE_CHECK(merge_ids[0] == 8);
  const std::vector<int> plain_ids = {0, 1, 2, 2, 3, 4};
  const std::string plain_text = reference->decode(plain_ids);
  TGE_CHECK(plain_text == "hello!");

  static std::atomic<int> cache_counter{0};
  std::error_code ignored;
  const std::filesystem::path cache_dir =
      std::filesystem::temp_directory_path(ignored) /
      ("tge-tokenizer-cache-test." +
       std::to_string(cache_counter.fetch_add(1, std::memory_order_relaxed)));
  std::filesystem::remove_all(cache_dir, ignored);

  const auto check_matches = [&](tge::models::Tokenizer& tokenizer) {
    TGE_CHECK(tokenizer.encode("hello!") == control_ids);
    TGE_CHECK(tokenizer.encode("!hellohello!") == std::vector<int>({4, 5, 5, 4}));
    TGE_CHECK(tokenizer.encode("hell!") == std::vector<int>({0, 1, 2, 2, 4}));
    TGE_CHECK(tokenizer.encode("use") == merge_ids);
    TGE_CHECK(tokenizer.decode(plain_ids) == plain_text);
    TGE_CHECK(tokenizer.vocab_size() == reference->vocab_size());
    TGE_CHECK(tokenizer.llama_bpe() == reference->llama_bpe());
    TGE_CHECK(tokenizer.spm() == reference->spm());
  };

  const std::unique_ptr<tge::models::Tokenizer> cold =
      tge::models::Tokenizer::from_path(temp.path(), error, cache_dir.string());
  TGE_REQUIRE(cold != nullptr);
  check_matches(*cold);

  int sidecars = 0;
  for (const auto& entry : std::filesystem::directory_iterator(cache_dir)) {
    if (entry.path().extension() == ".bin") {
      ++sidecars;
    }
  }
  TGE_CHECK(sidecars == 1);

  const std::unique_ptr<tge::models::Tokenizer> warm =
      tge::models::Tokenizer::from_path(temp.path(), error, cache_dir.string());
  TGE_REQUIRE(warm != nullptr);
  check_matches(*warm);

  // Truncate every sidecar to its magic: load must reject it and rebuild.
  for (const auto& entry : std::filesystem::directory_iterator(cache_dir)) {
    if (entry.path().extension() != ".bin") {
      continue;
    }
    std::ofstream stream(entry.path(), std::ios::binary | std::ios::trunc);
    stream.write("TGTS", 4);
  }
  const std::unique_ptr<tge::models::Tokenizer> rebuilt =
      tge::models::Tokenizer::from_path(temp.path(), error, cache_dir.string());
  TGE_REQUIRE(rebuilt != nullptr);
  check_matches(*rebuilt);

  std::filesystem::remove_all(cache_dir, ignored);
}

TGE_TEST(tokenizer_special_scan_handles_shared_prefixes) {
  // Test no special tokens, one starting byte, and multiple starting bytes.
  for (int mode = 0; mode < 3; ++mode) {
    std::vector<std::uint8_t> out;
    put_u32(out, 0x46554747u);
    put_u32(out, 3);
    put_u64(out, 0);
    put_u64(out, 2);
    put_string(out, "tokenizer.ggml.tokens");
    put_u32(out, 9);
    put_u32(out, 8);
    put_u64(out, 8);
    for (const char* piece : {"a", "<", ">", "x", "<x>", "<xx>", "!x!", "!"}) {
      put_string(out, piece);
    }
    put_string(out, "tokenizer.ggml.token_type");
    put_u32(out, 9);
    put_u32(out, 5);
    put_u64(out, 8);
    for (int i = 0; i < 8; ++i) {
      put_u32(out, (mode > 0 && (i == 4 || i == 5)) ||
                           (mode == 2 && i == 6) ? 3 : 1);
    }
    const TempFile temp(out, "tge_gguf_special_scan.gguf");
    const auto file = tge::gguf::File::open(temp.path());
    std::string error;
    const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
    TGE_REQUIRE(tokenizer != nullptr);
    TGE_CHECK(tokenizer->encode("a<a") == std::vector<int>({0, 1, 0}));
    TGE_CHECK(tokenizer->encode("<x>", false) == std::vector<int>({1, 3, 2}));
    if (mode > 0) {
      TGE_CHECK(tokenizer->encode("a<xx><x><a") ==
                std::vector<int>({0, 5, 4, 1, 0}));
      TGE_CHECK(tokenizer->encode("<x><xx>") == std::vector<int>({4, 5}));
      std::vector<int> dense_expected(50, 1);
      dense_expected.push_back(4);
      dense_expected.push_back(0);
      TGE_CHECK(tokenizer->encode(std::string(50, '<') + "<x>a") == dense_expected);
    } else {
      TGE_CHECK(tokenizer->encode("a<x>") == std::vector<int>({0, 1, 3, 2}));
    }
    if (mode == 2) {
      TGE_CHECK(tokenizer->encode("a!x!<x>") == std::vector<int>({0, 6, 4}));
    }
  }
}

TGE_TEST(tokenizer_decodes_byte_level_pieces) {
  // Three pieces in the GPT-2 representation: space, "hello", "!".
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 1);  // metadata entries
  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);  // array
  put_u32(out, 8);  // of strings
  put_u64(out, 3);
  put_string(out, "\xC4\xA0");  // U+0120, the byte-level stand-in for a space
  put_string(out, "hello");
  put_string(out, "!");

  const TempFile temp(out, "tge_gguf_tokens.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());

  std::string error;
  const std::unique_ptr<tge::models::Tokenizer> tokenizer =
      tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);
  TGE_CHECK(tokenizer->vocab_size() == 3);

  const std::vector<int> ids = {0, 1, 2};
  TGE_CHECK(tokenizer->decode(ids) == " hello!");
}

TGE_TEST(tokenizer_decode_does_not_swallow_after_malformed_utf8) {
  // Regression: a truncated multi-byte sequence set position to end-of-piece
  // and dropped the ASCII byte after it. Decoding must advance one byte on an
  // invalid lead and keep the following text.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 1);  // metadata entries
  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);  // array
  put_u32(out, 8);  // of strings
  put_u64(out, 1);
  put_string(out, std::string("\xE9") + "a");
  const TempFile temp(out, "tge_gguf_bad_utf8.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);
  TGE_CHECK(tokenizer->decode({0}) == "a");
}

TGE_TEST(tokenizer_matches_control_tokens_in_text) {
  // A control token and a four-letter word. The token-type table marks index 0
  // as CONTROL (3), which is how a chat template stays one id when typed.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 3);  // metadata entries

  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);  // array
  put_u32(out, 8);  // of strings
  put_u64(out, 7);
  for (const char* piece :
       {"<|im_start|>", "user", "u", "s", "e", "r", "<tool_call>"}) {
    put_string(out, piece);
  }

  put_string(out, "tokenizer.ggml.merges");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, 3);
  for (const char* rule : {"u s", "us e", "use r"}) {
    put_string(out, rule);
  }

  put_string(out, "tokenizer.ggml.token_type");
  put_u32(out, 9);  // array
  put_u32(out, 5);  // int32
  put_u64(out, 7);
  for (const std::uint32_t type : {3u, 1u, 1u, 1u, 1u, 1u, 4u}) {
    put_u32(out, type);
  }

  const TempFile temp(out, "tge_gguf_control.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());

  std::string error;
  const std::unique_ptr<tge::models::Tokenizer> tokenizer =
      tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);

  const std::vector<int> alone = tokenizer->encode("<|im_start|>");
  TGE_REQUIRE(alone.size() == 1);
  TGE_CHECK(alone[0] == 0);

  const std::vector<int> tagged = tokenizer->encode("<|im_start|>user");
  TGE_REQUIRE(tagged.size() == 2);
  TGE_CHECK(tagged[0] == 0);
  TGE_CHECK(tagged[1] == 1);

  const std::vector<int> plain = tokenizer->encode("user");
  TGE_REQUIRE(plain.size() == 1);
  TGE_CHECK(plain[0] == 1);

  // Decoding omits the control id instead of printing its literal text, but a
  // USER_DEFINED token like <tool_call> is ordinary output.
  TGE_CHECK(tokenizer->decode({0, 1}) == "user");
  TGE_CHECK(tokenizer->decode({0}) == "");
  TGE_CHECK(tokenizer->decode({6}) == "<tool_call>");

  const std::vector<int> tool = tokenizer->encode("<tool_call>");
  TGE_REQUIRE(tool.size() == 1);
  TGE_CHECK(tool[0] == 6);

  // A server tokenising user content must not let it forge an added token:
  // on the plain path the special's characters are unencodable here, which
  // is now a loud error instead of a silently partial id list.
  bool threw_raw = false;
  try {
    (void)tokenizer->encode("<tool_call>", false);
  } catch (...) {
    threw_raw = true;
  }
  TGE_CHECK(threw_raw);
}

TGE_TEST(tokenizer_plain_path_cannot_forge_fused_special) {
  // Regression: encode_plain looked fused BPE symbols up in the full vocab,
  // so merge rules could fuse user text into a CONTROL/USER_DEFINED id even
  // with match_special=false. Specials are matched literally only.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 3);  // metadata entries

  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, 7);
  for (const char* piece : {"control", "c", "o", "n", "t", "r", "l"}) {
    put_string(out, piece);
  }

  put_string(out, "tokenizer.ggml.merges");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, 5);
  for (const char* rule : {"c o", "co n", "con t", "cont r", "contr l"}) {
    put_string(out, rule);
  }

  put_string(out, "tokenizer.ggml.token_type");
  put_u32(out, 9);
  put_u32(out, 5);  // int32
  put_u64(out, 7);
  for (const std::uint32_t type : {4u, 1u, 1u, 1u, 1u, 1u, 1u}) {
    put_u32(out, type);
  }

  const TempFile temp(out, "tge_gguf_forge.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);

  // Literal path still reaches the special id; the plain path must not,
  // even though merges fuse the same letters.
  const std::vector<int> literal = tokenizer->encode("control");
  TGE_REQUIRE(literal.size() == 1);
  TGE_CHECK(literal[0] == 0);
  const std::vector<int> raw = tokenizer->encode("control", false);
  TGE_CHECK(!(raw.size() == 1 && raw[0] == 0));
  // "control" is seven letters; with the fused piece erased from the plain
  // vocabulary it must fall back to one id per letter.
  TGE_REQUIRE(raw.size() == 7);
  for (const int id : raw) {
    TGE_CHECK(id != 0);
  }
}

TGE_TEST(tokenizer_matches_the_reference_split_rules) {
  // Byte-level vocabulary for the reference splitter's two optional-character
  // rules: an optional space leads a punctuation run, and one non-letter,
  // non-digit character leads a letter run.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 3);  // metadata entries

  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);  // array
  put_u32(out, 8);  // of strings
  put_u64(out, 16);
  for (const char* piece : {"x",         "=",   "\xC4\xA0=", "y",   "\xC4\xA0y",
                            "+",         "\xC4\xA0+", "z", "\xC4\xA0z", "[i",
                            "[",         "i",   ".com",     ".",   "com",
                            "<tool_call>"}) {
    put_string(out, piece);
  }

  put_string(out, "tokenizer.ggml.merges");
  put_u32(out, 9);  // array
  put_u32(out, 8);  // of strings
  put_u64(out, 8);
  for (const char* rule : {"\xC4\xA0 =", "\xC4\xA0 y", "\xC4\xA0 +",
                           "\xC4\xA0 z", "[ i", ". c", ".c o", ".co m"}) {
    put_string(out, rule);
  }

  put_string(out, "tokenizer.ggml.token_type");
  put_u32(out, 9);  // array
  put_u32(out, 5);  // int32
  put_u64(out, 16);
  for (int index = 0; index < 16; ++index) {
    put_u32(out, index == 15 ? 4u : 1u);
  }

  const TempFile temp(out, "tge_gguf_splits.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());

  std::string error;
  const std::unique_ptr<tge::models::Tokenizer> tokenizer =
      tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);

  // `x = y + z` is five pieces in the reference: x, " =", " y", " +", " z".
  const std::vector<int> spaced = tokenizer->encode("x = y + z");
  TGE_REQUIRE(spaced.size() == 5);
  TGE_CHECK(spaced[0] == 0);
  TGE_CHECK(spaced[1] == 2);
  TGE_CHECK(spaced[2] == 4);
  TGE_CHECK(spaced[3] == 6);
  TGE_CHECK(spaced[4] == 8);

  // A single leading punctuation character joins the letter run after it.
  const std::vector<int> bracket = tokenizer->encode("[i");
  TGE_REQUIRE(bracket.size() == 1);
  TGE_CHECK(bracket[0] == 9);

  const std::vector<int> dotcom = tokenizer->encode(".com");
  TGE_REQUIRE(dotcom.size() == 1);
  TGE_CHECK(dotcom[0] == 12);
}

namespace {

std::string mapped_byte_symbol(int byte) {
  static const std::vector<std::string> table = [] {
    std::vector<std::string> symbols(256);
    int next = 0;
    for (int value = 0; value < 256; ++value) {
      const bool printable =
          (value >= '!' && value <= '~') || (value >= 161 && value <= 172) ||
          (value >= 174 && value <= 255);
      const int code_point = printable ? value : 256 + next++;
      std::string symbol;
      if (code_point < 0x80) {
        symbol.push_back(static_cast<char>(code_point));
      } else {
        symbol.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
        symbol.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
      }
      symbols[static_cast<std::size_t>(value)] = symbol;
    }
    return symbols;
  }();
  return table[static_cast<std::size_t>(byte)];
}

std::string mapped_text(const std::string& text) {
  std::string out;
  for (const unsigned char byte : text) {
    out += mapped_byte_symbol(byte);
  }
  return out;
}

std::vector<std::uint8_t> build_byte_vocab(
    const std::vector<std::string>& extra_tokens,
    const std::vector<std::string>& merges) {
  std::vector<std::string> tokens;
  tokens.reserve(256 + extra_tokens.size());
  for (int byte = 0; byte < 256; ++byte) {
    tokens.push_back(mapped_byte_symbol(byte));
  }
  for (const std::string& token : extra_tokens) {
    tokens.push_back(token);
  }
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 2);  // metadata entries
  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);  // array
  put_u32(out, 8);  // of strings
  put_u64(out, tokens.size());
  for (const std::string& token : tokens) {
    put_string(out, token);
  }
  put_string(out, "tokenizer.ggml.merges");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, merges.size());
  for (const std::string& merge : merges) {
    put_string(out, merge);
  }
  return out;
}

}  // namespace

TGE_TEST(tokenizer_whitespace_matches_reference_splitter) {
  // Regression: the procedural splitter consumed spaces after a newline,
  // emitted spaces before a newline apart from it, and split a tab off a
  // following word, diverging from the reference rules on indented code.
  const std::string space = mapped_text(" ");
  const std::string tab = mapped_text("\t");
  const std::string newline = mapped_text("\n");
  const std::string two_spaces = mapped_text("  ");
  const std::string two_spaces_newline = mapped_text("  \n");
  const std::string tab_newline = mapped_text("\t\n");
  std::vector<std::string> targets = {
      two_spaces, space + "x", mapped_text("\thello"),
      two_spaces_newline, tab_newline, "hello"};
  std::vector<std::string> merges = {
      space + " " + space,
      space + " x",
      tab + " h",
      tab + "h e",
      tab + "he l",
      tab + "hel l",
      tab + "hell o",
      two_spaces + " " + newline,
      tab + " " + newline,
      "h e",
      "he l",
      "hel l",
      "hell o",
  };
  const TempFile temp(build_byte_vocab(targets, merges),
                      "tge_gguf_ws_split.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);

  // Reference pieces: "\n", "  ", " x".
  TGE_CHECK(tokenizer->encode("\n   x") == std::vector<int>({10, 256, 257}));
  // "\thello" is one piece, not tab + word.
  TGE_CHECK(tokenizer->encode("\thello") == std::vector<int>({258}));
  // Spaces before a newline bind to it: "x", "  \n", "y".
  TGE_CHECK(tokenizer->encode("x  \ny") == std::vector<int>({120, 259, 121}));
  // "\t\n" then "hello".
  TGE_CHECK(tokenizer->encode("\t\nhello") ==
            std::vector<int>({260, 261}));
}

TGE_TEST(tokenizer_cache_rejects_malformed_spm_state) {
  // A sidecar claiming SPM mode without a per-piece score table used to load
  // and leave encode_spm indexing scores_ past the end. Corruption must be a
  // silent cache miss that rebuilds from the model.
  const TempFile temp(
      build_byte_vocab({"hello"}, {"h e", "he l", "hel l", "hell o"}),
      "tge_gguf_cache_bad.gguf");
  static std::atomic<int> counter{0};
  std::error_code ignored;
  const std::filesystem::path cache_dir =
      std::filesystem::temp_directory_path(ignored) /
      ("tge-tokenizer-cache-bad." +
       std::to_string(counter.fetch_add(1, std::memory_order_relaxed)));
  std::filesystem::remove_all(cache_dir, ignored);
  std::string error;
  const auto cold = tge::models::Tokenizer::from_path(
      temp.path(), error, cache_dir.string());
  TGE_REQUIRE(cold != nullptr);
  TGE_CHECK(cold->encode("hello") == std::vector<int>({256}));

  std::filesystem::path sidecar;
  for (const auto& entry : std::filesystem::directory_iterator(cache_dir)) {
    if (entry.path().extension() == ".bin") {
      sidecar = entry.path();
    }
  }
  TGE_REQUIRE(!sidecar.empty());
  std::vector<std::uint8_t> bytes(
      static_cast<std::size_t>(std::filesystem::file_size(sidecar)), 0);
  {
    std::ifstream in(sidecar, std::ios::binary);
    TGE_REQUIRE(static_cast<bool>(
        in.read(reinterpret_cast<char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()))));
  }
  const std::size_t spm_offset = bytes.size() - sizeof(int) * 256 - 8;
  TGE_REQUIRE(spm_offset < bytes.size());
  TGE_CHECK(bytes[spm_offset] == 0);
  bytes[spm_offset] = 1;  // spm_ = true while scores_ stays empty
  {
    std::ofstream out(sidecar,
                      std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }

  const auto warm = tge::models::Tokenizer::from_path(
      temp.path(), error, cache_dir.string());
  TGE_REQUIRE(warm != nullptr);
  TGE_CHECK(!warm->spm());
  TGE_CHECK(warm->encode("hello") == std::vector<int>({256}));
  std::filesystem::remove_all(cache_dir, ignored);
}

TGE_TEST(tokenizer_groups_digits_for_llama_bpe_only) {
  // tiktoken groups digit runs greedily left-to-right in threes ("12345"
  // splits "123"|"45", "1999" splits "199"|"9"); the Qwen2 splitter this
  // engine verified first keeps one digit per piece. The merge list below
  // can only reassemble groups the pre-tokenizer actually emits, so the
  // expected ids distinguish the two rules exactly.
  auto build = [](const char* pre) {
    std::vector<std::uint8_t> out;
    put_u32(out, 0x46554747u);
    put_u32(out, 3);
    put_u64(out, 0);  // tensors
    put_u64(out, 3);  // metadata entries
    put_string(out, "tokenizer.ggml.tokens");
    put_u32(out, 9);  // array
    put_u32(out, 8);  // of strings
    put_u64(out, 16);
    for (const char* piece :
         {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "12", "123",
          "45", "19", "199", "a"}) {
      put_string(out, piece);
    }
    put_string(out, "tokenizer.ggml.merges");
    put_u32(out, 9);  // array
    put_u32(out, 8);  // of strings
    put_u64(out, 5);
    for (const char* rule : {"1 2", "12 3", "4 5", "1 9", "19 9"}) {
      put_string(out, rule);
    }
    put_string(out, "tokenizer.ggml.pre");
    put_u32(out, 8);  // string
    put_string(out, pre);
    return out;
  };

  for (const char* pre : {"qwen2", "unknown-splitter"}) {
    const TempFile temp(build(pre), "tge_gguf_qwen_digits.gguf");
    const tge::gguf::File file = tge::gguf::File::open(temp.path());
    std::string error;
    const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
    TGE_REQUIRE(tokenizer != nullptr);
    TGE_REQUIRE(!tokenizer->llama_bpe());
    const std::vector<int> split = tokenizer->encode("12345");
    TGE_REQUIRE(split == std::vector<int>({1, 2, 3, 4, 5}));
    const std::vector<int> mixed = tokenizer->encode("12a34");
    TGE_REQUIRE(mixed == std::vector<int>({1, 2, 15, 3, 4}));
  }

  {
    const TempFile temp(build("llama-bpe"), "tge_gguf_llama_digits.gguf");
    const tge::gguf::File file = tge::gguf::File::open(temp.path());
    std::string error;
    const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
    TGE_REQUIRE(tokenizer != nullptr);
    TGE_REQUIRE(tokenizer->llama_bpe());
    // Greedy left-to-right triples: "123"|"45", "199"|"9".
    const std::vector<int> grouped = tokenizer->encode("12345");
    TGE_REQUIRE(grouped == std::vector<int>({11, 12}));
    const std::vector<int> grouped1999 = tokenizer->encode("1999");
    TGE_REQUIRE(grouped1999 == std::vector<int>({14, 9}));
    // A letter breaks the run: ["12"] reassembles, ["34"] has no merge.
    const std::vector<int> mixed = tokenizer->encode("12a34");
    TGE_REQUIRE(mixed == std::vector<int>({10, 15, 3, 4}));
  }
}

TGE_TEST(config_reads_end_token_ids) {  const auto put_uint = [](std::vector<std::uint8_t>& out, const char* key,
                           std::uint32_t value) {
    put_string(out, key);
    put_u32(out, 4);  // u32
    put_u32(out, value);
  };
  const auto put_float = [](std::vector<std::uint8_t>& out, const char* key,
                            float value) {
    put_string(out, key);
    put_u32(out, 6);  // f32;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    put_u32(out, bits);
  };

  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);   // tensors
  put_u64(out, 13);  // metadata entries

  put_string(out, "general.architecture");
  put_u32(out, 8);
  put_string(out, "qwen2");
  put_uint(out, "qwen2.block_count", 1);
  put_uint(out, "qwen2.embedding_length", 8);
  put_uint(out, "qwen2.feed_forward_length", 16);
  put_uint(out, "qwen2.attention.head_count", 2);
  put_uint(out, "qwen2.attention.head_count_kv", 1);
  put_uint(out, "qwen2.context_length", 16);
  put_float(out, "qwen2.layer_norm_rms_epsilon", 1e-6F);
  put_float(out, "qwen2.rope.freq_base", 10000.0F);
  put_uint(out, "tokenizer.ggml.eos_token_id", 151645);
  put_uint(out, "tokenizer.ggml.eot_token_id", 151646);
  put_uint(out, "tokenizer.ggml.bos_token_id", 151643);
  put_string(out, "tokenizer.ggml.eos_token_ids");
  put_u32(out, 9);  // array
  put_u32(out, 4);  // u32
  put_u64(out, 2);
  put_u32(out, 151646);
  put_u32(out, 151647);

  const TempFile temp(out, "tge_gguf_config.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  const tge::models::Qwen2Config config = tge::models::read_config(file);

  TGE_CHECK(config.eos_token_id == 151645);  TGE_CHECK(config.eot_token_id == 151646);
  TGE_CHECK(config.is_end_token(151643));  // Qwen end-of-text / BOS
  TGE_CHECK(config.is_end_token(151645));  // eos
  TGE_CHECK(config.is_end_token(151646));  // eot and eos_token_ids
  TGE_CHECK(config.is_end_token(151647));  // eos_token_ids
  TGE_CHECK(!config.is_end_token(0));
  TGE_CHECK(!config.is_end_token(-1));
}

namespace {

std::vector<std::uint8_t> build_stop_config(const char* architecture,
                                            bool string_eos,
                                            bool with_stop_ids) {
  const auto put_uint = [](std::vector<std::uint8_t>& out, const char* key,
                           std::uint32_t value) {
    put_string(out, key);
    put_u32(out, 4);
    put_u32(out, value);
  };
  const auto put_float = [](std::vector<std::uint8_t>& out, const char* key,
                            float value) {
    put_string(out, key);
    put_u32(out, 6);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    put_u32(out, bits);
  };
  const std::string prefix = std::string(architecture) + ".";
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);
  put_u64(out, with_stop_ids ? 13 : 9);
  put_string(out, "general.architecture");
  put_u32(out, 8);
  put_string(out, architecture);
  put_uint(out, (prefix + "block_count").c_str(), 1);
  put_uint(out, (prefix + "embedding_length").c_str(), 8);
  put_uint(out, (prefix + "feed_forward_length").c_str(), 16);
  put_uint(out, (prefix + "attention.head_count").c_str(), 2);
  put_uint(out, (prefix + "attention.head_count_kv").c_str(), 1);
  put_uint(out, (prefix + "context_length").c_str(), 16);
  put_float(out, (prefix + "layer_norm_rms_epsilon").c_str(), 1e-6F);
  put_float(out, (prefix + "rope.freq_base").c_str(), 10000.0F);
  if (with_stop_ids) {
    if (string_eos) {
      put_string(out, "tokenizer.ggml.eos_token_id");
      put_u32(out, 8);
      put_string(out, "not-a-number");
    } else {
      put_uint(out, "tokenizer.ggml.eos_token_id", 151645);
    }
    put_uint(out, "tokenizer.ggml.eot_token_id", 151646);
    put_uint(out, "tokenizer.ggml.bos_token_id", 151643);
    put_string(out, "tokenizer.ggml.eos_token_ids");
    put_u32(out, 9);
    put_u32(out, 4);
    put_u64(out, 1);
    put_u32(out, 151647);
  }
  return out;
}

std::vector<std::uint8_t> build_one_tensor(std::uint64_t ne0,
                                           std::uint32_t type,
                                           std::uint64_t offset,
                                           std::size_t data_bytes) {
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 1);
  put_u64(out, 0);
  put_string(out, "w");
  put_u32(out, 2);
  put_u64(out, ne0);
  put_u64(out, 1);
  put_u32(out, type);
  put_u64(out, offset);
  while (out.size() % 32 != 0) {
    out.push_back(0);
  }
  out.resize(out.size() + data_bytes, 0);
  return out;
}

}  // namespace

TGE_TEST(config_qwen_end_token_is_case_insensitive) {
  const TempFile temp(build_stop_config("Qwen2", false, true),
                      "tge_gguf_config_case.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  const tge::models::Qwen2Config config = tge::models::read_config(file);
  TGE_CHECK(config.is_end_token(151643));  // BOS/end-of-text, capital-Q file
}

TGE_TEST(config_rejects_a_non_numeric_stop_id) {
  const TempFile temp(build_stop_config("qwen2", true, true),
                      "tge_gguf_config_type.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  bool threw = false;
  try {
    (void)tge::models::read_config(file);
  } catch (const std::exception&) {
    threw = true;
  }
  TGE_CHECK(threw);
}

TGE_TEST(config_can_declare_no_stop_ids) {
  const TempFile temp(build_stop_config("qwen2", false, false),
                      "tge_gguf_config_nostop.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  const tge::models::Qwen2Config config = tge::models::read_config(file);
  TGE_CHECK(config.end_token_ids.empty());
}

TGE_TEST(config_rejects_oversized_kv_dimension) {
  // Regression: head_count_kv * key_length overflowed int and wrapped to a
  // meaningless kv_dim instead of being rejected as malformed metadata.
  const auto put_uint = [](std::vector<std::uint8_t>& out, const char* key,
                           std::uint32_t value) {
    put_string(out, key);
    put_u32(out, 4);  // u32
    put_u32(out, value);
  };
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 8);  // metadata entries
  put_string(out, "general.architecture");
  put_u32(out, 8);
  put_string(out, "qwen2");
  put_uint(out, "qwen2.block_count", 1);
  put_uint(out, "qwen2.embedding_length", 65536);
  put_uint(out, "qwen2.feed_forward_length", 16);
  put_uint(out, "qwen2.attention.head_count", 65536);
  put_uint(out, "qwen2.attention.head_count_kv", 65536);
  put_uint(out, "qwen2.context_length", 16);
  put_uint(out, "qwen2.attention.key_length", 65536);
  const TempFile temp(out, "tge_gguf_config_wide.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  bool threw = false;
  try {
    (void)tge::models::read_config(file);
  } catch (const std::exception&) {
    threw = true;
  }
  TGE_CHECK(threw);
}

TGE_TEST(gguf_tensor_range_is_wrap_safe) {
  TGE_CHECK(tge::gguf::tensor_range_fits(96, 0, 68, 164));
  TGE_CHECK(!tge::gguf::tensor_range_fits(
      96, std::numeric_limits<std::uint64_t>::max() - 10, 68, 164));
}

TGE_TEST(gguf_rejects_a_tensor_byte_size_overflow) {
  // `blocks * 34` wraps to 16 for this shape: before the checked multiply the
  // parser accepted it as a 16-byte tensor instead of rejecting the file.
  const std::uint64_t blocks =
      std::numeric_limits<std::uint64_t>::max() / 34 + 1;
  const std::uint64_t elements = blocks * 32;
  const std::vector<std::uint8_t> bytes =
      build_one_tensor(elements, 8, 0, 64);
  TGE_CHECK(open_throws(bytes, "tge_gguf_bytes.gguf"));
}

namespace {

void put_phi_key_u32(std::vector<std::uint8_t>& out, const char* key,
                     std::uint32_t value) {
  put_string(out, key);
  put_u32(out, 4);  // u32
  put_u32(out, value);
}

void put_phi_key_f32(std::vector<std::uint8_t>& out, const char* key,
                     float value) {
  put_string(out, key);
  put_u32(out, 6);  // f32
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  put_u32(out, bits);
}

/// Minimal phi3-style header: the epsilon lives under the `attention.` infix
/// and the rope rotates the whole head. `rope_dim` overrides the dimension
/// count so the partial-RoPE guard has something to reject. An `attn`
/// factor below zero omits the key (absent means 1.0); `scaling` null
/// omits the scaling-type key.
std::vector<std::uint8_t> build_phi_config(std::uint32_t rope_dim,
                                           float attn = -1.0F,
                                           const char* scaling = nullptr) {
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);  // "GGUF"
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  std::uint64_t entries = 11;
  if (attn >= 0.0F) {
    ++entries;
  }
  if (scaling != nullptr) {
    ++entries;
  }
  put_u64(out, entries);  // metadata entries

  put_string(out, "general.architecture");
  put_u32(out, 8);
  put_string(out, "phi3");
  put_phi_key_u32(out, "phi3.block_count", 1);
  put_phi_key_u32(out, "phi3.embedding_length", 32);
  put_phi_key_u32(out, "phi3.feed_forward_length", 64);
  put_phi_key_u32(out, "phi3.attention.head_count", 2);
  put_phi_key_u32(out, "phi3.attention.head_count_kv", 1);
  put_phi_key_u32(out, "phi3.context_length", 16);
  put_phi_key_f32(out, "phi3.attention.layer_norm_rms_epsilon", 1e-5F);
  put_phi_key_f32(out, "phi3.rope.freq_base", 10000.0F);
  put_phi_key_u32(out, "phi3.rope.dimension_count", rope_dim);
  if (attn >= 0.0F) {
    put_phi_key_f32(out, "phi3.rope.scaling.attn_factor", attn);
  }
  if (scaling != nullptr) {
    put_string(out, "phi3.rope.scaling.type");
    put_u32(out, 8);  // string
    put_string(out, scaling);
  }
  put_phi_key_u32(out, "tokenizer.ggml.eos_token_id", 32000);
  return out;
}

bool read_phi_config_throws(const std::vector<std::uint8_t>& bytes,
                            const char* name) {
  const TempFile temp(bytes, name);
  try {
    const tge::gguf::File file = tge::gguf::File::open(temp.path());
    (void)tge::models::read_config(file);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

/// One tensor entry plus zero payload reservation: the caller appends the
/// payload bytes after the header is padded to the file alignment.
void put_tensor(std::vector<std::uint8_t>& out, const char* name,
                std::uint32_t rank, std::uint64_t ne0, std::uint64_t ne1,
                std::uint32_t type, std::uint64_t offset) {
  put_string(out, name);
  put_u32(out, rank);
  put_u64(out, ne0);
  if (rank > 1) {
    put_u64(out, ne1);
  }
  put_u32(out, type);
  put_u64(out, offset);
}

void put_tensor_f32(std::vector<std::uint8_t>& out, const char* name,
                    std::uint64_t elements, std::uint64_t offset) {
  put_string(out, name);
  put_u32(out, 1);  // rank
  put_u64(out, elements);
  put_u32(out, 0);  // F32
  put_u64(out, offset);
}

}  // namespace

TGE_TEST(config_prefers_the_attention_prefixed_epsilon) {
  // Phi-3.5 names it `phi3.attention.layer_norm_rms_epsilon` (1e-5); the
  // loader used to read only the unprefixed key and silently ran 1e-6.
  const TempFile temp(build_phi_config(16), "tge_gguf_phi_eps.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  const tge::models::Qwen2Config config = tge::models::read_config(file);
  TGE_CHECK(config.rms_epsilon == 1e-5F);
  TGE_CHECK(config.rope_interleaved == false);  // phi3 is NeoX-family
  TGE_CHECK(config.has_yarn_factors == false);
}

TGE_TEST(config_rejects_a_partial_rope) {
  // Head width is 16 here (32 / 2 heads); a file rotating only 8 of them
  // would mis-rotate under the full-head tables, so it stops at the config.
  TGE_CHECK(read_phi_config_throws(build_phi_config(8),
                                   "tge_gguf_phi_rope.gguf"));
  TGE_CHECK(!read_phi_config_throws(build_phi_config(16),
                                    "tge_gguf_phi_rope_ok.gguf"));
}

TGE_TEST(config_reads_the_yarn_magnitude_scale) {
  // Absent key means 1.0: every existing model keeps its tables exactly.
  {
    const TempFile temp(build_phi_config(16), "tge_gguf_phi_yarn0.gguf");
    const tge::gguf::File file = tge::gguf::File::open(temp.path());
    const tge::models::Qwen2Config config = tge::models::read_config(file);
    TGE_CHECK(config.rope_attn_factor == 1.0F);
  }
  // Phi-3.5 names 1.19024; su/longrope and linear pass through, classic
  // YaRN blending stops loudly instead of running unblended.
  {
    const TempFile temp(build_phi_config(16, 1.19024F, "longrope"),
                        "tge_gguf_phi_yarn1.gguf");
    const tge::gguf::File file = tge::gguf::File::open(temp.path());
    const tge::models::Qwen2Config config = tge::models::read_config(file);
    TGE_CHECK(config.rope_attn_factor == 1.19024F);
  }
  TGE_CHECK(read_phi_config_throws(build_phi_config(16, 1.0F, "yarn"),
                                   "tge_gguf_phi_yarn2.gguf"));
}

/// Zero-weight one-block phi3-shaped model bytes shared by the load test
/// and the forward smoke test below. `patterned` fills the tensors with
/// deterministic non-zero values so cross-slot KV corruption is observable.
std::vector<std::uint8_t> build_phi_model(bool patterned = false);

TGE_TEST(model_decode_threads_override_round_trip) {
  const TempFile temp(build_phi_model(), "tge_gguf_decode_threads.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16, false, false, false);
  TGE_REQUIRE(model != nullptr);
  const int default_threads = model->decode_threads();
  TGE_CHECK(default_threads >= 1);
  model->set_threads(5);
  TGE_CHECK(model->decode_threads() == 5);
  model->set_threads(0);
  TGE_CHECK(model->decode_threads() == default_threads);
}

TGE_TEST(kv_layer_offset_addresses_sequences) {
  TGE_CHECK(tge::models::Qwen2::kv_layer_offset(0, 0, 2, 16, 8) == 0);
  TGE_CHECK(tge::models::Qwen2::kv_layer_offset(1, 0, 2, 16, 8) == 256);
  TGE_CHECK(tge::models::Qwen2::kv_layer_offset(1, 1, 2, 16, 8) == 384);
}

TGE_TEST(model_forward_addresses_each_sequence) {
  // `forward` used to write slot 0 while `sequence_count()` advertised more.
  // Both slots must be independently addressable, an out-of-range slot must
  // fail loudly, and a per-slot reset must leave the other slot usable.
  const TempFile temp(build_phi_model(), "tge_gguf_phi_sequences.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16, false, false, false, 2);
  TGE_REQUIRE(model != nullptr);
  TGE_CHECK(model->sequence_count() == 2);
  const int prompt0[] = {1, 2, 3, 4};
  const int prompt1[] = {5, 6, 7, 8};
  TGE_REQUIRE(model->prefill(prompt0, 4, 0, 0) != nullptr);
  TGE_REQUIRE(model->prefill(prompt1, 4, 0, 1) != nullptr);
  const int vocab = model->vocab_size();
  const float* out0 = model->forward(0, 9, 4);
  TGE_REQUIRE(out0 != nullptr);
  for (int index = 0; index < vocab; ++index) {
    TGE_CHECK(std::isfinite(out0[index]));
  }
  const float* out1 = model->forward(1, 10, 4);
  TGE_REQUIRE(out1 != nullptr);
  for (int index = 0; index < vocab; ++index) {
    TGE_CHECK(std::isfinite(out1[index]));
  }
  bool threw = false;
  try {
    (void)model->forward(2, 9, 4);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  TGE_CHECK(threw);

  model->reset_cache(1);
  TGE_REQUIRE(model->forward(0, 11, 5) != nullptr);
  threw = false;
  try {
    model->reset_cache(2);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  TGE_CHECK(threw);
}

TGE_TEST(model_rejects_i8_kv_with_unaligned_kv_dim) {
  // The i8 cache indexes one scale per 32 values; a kv_dim that is not a
  // multiple used to truncate silently and mis-index the scale array.
  const TempFile temp(build_phi_model(), "tge_gguf_phi_i8.gguf");
  std::string error;
  const std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16, false, false, true);
  TGE_CHECK(model == nullptr);
  TGE_CHECK(error.find("multiple of 32") != std::string::npos);
}

TGE_TEST(model_sequence_slots_are_independent) {
  // Abstract property: with deterministic non-zero weights, the history in
  // slot 1 must be exactly the history a fresh single-slot model sees. Any
  // cross-slot write, slot-offset mistake, or CoW row mismatch breaks the
  // bit-for-bit comparison; the zero-weight fixture cannot see it.
  const TempFile temp(build_phi_model(true), "tge_gguf_phi_slots.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16, false, false, false, 2);
  TGE_REQUIRE(model != nullptr);
  const int vocab = model->config().vocab_size;
  TGE_REQUIRE(vocab == 64);
  const int prompt[] = {1, 2, 3, 4};
  const int decode[] = {9, 10, 11, 12};
  const int decode1[] = {13, 14, 15, 16};
  std::vector<std::vector<float>> seq0(4, std::vector<float>(vocab));
  std::vector<std::vector<float>> seq1(4, std::vector<float>(vocab));
  std::vector<std::vector<float>> fresh(4, std::vector<float>(vocab));

  TGE_REQUIRE(model->prefill(prompt, 4, 0, 0) != nullptr);
  for (int step = 0; step < 4; ++step) {
    const float* out = model->forward(0, decode[step], 4 + step);
    TGE_REQUIRE(out != nullptr);
    std::memcpy(seq0[static_cast<std::size_t>(step)].data(), out,
                sizeof(float) * static_cast<std::size_t>(vocab));
  }

  // Same prompt (exercises the CoW hit path) but a different decode history,
  // so a wrong-slot read in slot 1 sees different K/V rows and diverges.
  TGE_REQUIRE(model->prefill(prompt, 4, 0, 1) != nullptr);
  for (int step = 0; step < 4; ++step) {
    const float* out = model->forward(1, decode1[step], 4 + step);
    TGE_REQUIRE(out != nullptr);
    std::memcpy(seq1[static_cast<std::size_t>(step)].data(), out,
                sizeof(float) * static_cast<std::size_t>(vocab));
  }

  std::unique_ptr<tge::models::Qwen2> single =
      tge::models::Qwen2::load(temp.path(), error, 16);
  TGE_REQUIRE(single != nullptr);
  TGE_REQUIRE(single->prefill(prompt, 4, 0) != nullptr);
  for (int step = 0; step < 4; ++step) {
    const float* out = single->forward(decode[step], 4 + step);
    TGE_REQUIRE(out != nullptr);
    std::memcpy(fresh[static_cast<std::size_t>(step)].data(), out,
                sizeof(float) * static_cast<std::size_t>(vocab));
  }
  for (int step = 0; step < 4; ++step) {
    for (int index = 0; index < vocab; ++index) {
      TGE_CHECK(seq0[static_cast<std::size_t>(step)]
                       [static_cast<std::size_t>(index)] ==
                fresh[static_cast<std::size_t>(step)]
                     [static_cast<std::size_t>(index)]);
    }
  }

  single->reset_cache();
  TGE_REQUIRE(single->prefill(prompt, 4, 0) != nullptr);
  for (int step = 0; step < 4; ++step) {
    const float* out = single->forward(decode1[step], 4 + step);
    TGE_REQUIRE(out != nullptr);
    for (int index = 0; index < vocab; ++index) {
      TGE_CHECK(seq1[static_cast<std::size_t>(step)]
                       [static_cast<std::size_t>(index)] ==
                out[index]);
    }
  }
}

TGE_TEST(model_reset_one_slot_leaves_other_slots_intact) {
  // Abstract property: resetting slot 1 must not disturb slot 0's rows, and
  // slot 1 must replay exactly like a fresh slot afterwards.
  const TempFile temp(build_phi_model(true), "tge_gguf_phi_reset.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16, false, false, false, 2);
  TGE_REQUIRE(model != nullptr);
  const int vocab = model->config().vocab_size;
  const int prompt0[] = {1, 2, 3, 4};
  const int decode0[] = {9, 10, 11, 12};
  const int prompt1[] = {5, 6, 7, 8};
  const int decode1[] = {13, 14, 15, 16};

  TGE_REQUIRE(model->prefill(prompt0, 4, 0, 0) != nullptr);
  std::vector<float> slot0_snapshot(vocab);
  for (int step = 0; step < 4; ++step) {
    const float* out = model->forward(0, decode0[step], 4 + step);
    TGE_REQUIRE(out != nullptr);
    if (step == 3) {
      std::memcpy(slot0_snapshot.data(), out,
                  sizeof(float) * static_cast<std::size_t>(vocab));
    }
  }
  TGE_REQUIRE(model->prefill(prompt1, 4, 0, 1) != nullptr);
  for (int step = 0; step < 4; ++step) {
    TGE_REQUIRE(model->forward(1, decode1[step], 4 + step) != nullptr);
  }

  model->reset_cache(1);
  const float* replay = model->forward(0, decode0[3], 7);
  TGE_REQUIRE(replay != nullptr);
  for (int index = 0; index < vocab; ++index) {
    TGE_CHECK(replay[index] == slot0_snapshot[static_cast<std::size_t>(index)]);
  }

  TGE_REQUIRE(model->prefill(prompt1, 4, 0, 1) != nullptr);
  std::vector<std::vector<float>> reset1(4, std::vector<float>(vocab));
  for (int step = 0; step < 4; ++step) {
    const float* out = model->forward(1, decode1[step], 4 + step);
    TGE_REQUIRE(out != nullptr);
    std::memcpy(reset1[static_cast<std::size_t>(step)].data(), out,
                sizeof(float) * static_cast<std::size_t>(vocab));
  }

  std::unique_ptr<tge::models::Qwen2> single =
      tge::models::Qwen2::load(temp.path(), error, 16);
  TGE_REQUIRE(single != nullptr);
  TGE_REQUIRE(single->prefill(prompt1, 4, 0) != nullptr);
  for (int step = 0; step < 4; ++step) {
    const float* out = single->forward(decode1[step], 4 + step);
    TGE_REQUIRE(out != nullptr);
    for (int index = 0; index < vocab; ++index) {
      TGE_CHECK(reset1[static_cast<std::size_t>(step)]
                        [static_cast<std::size_t>(index)] ==
                out[index]);
    }
  }
}

TGE_TEST(multiprefix_table_populates_and_evicts_lru) {
  // Coverage for the 4-slot shared-prefix table (review-missing-multiprefix-
  // table-test): distinct prefixes populate separate slots, the longest run is
  // selected, a 5th distinct prefix evicts the least-recently-used slot, and a
  // populated prefix can prime a slot's cache while an unknown one cannot.
  // The table is per model instance; load() below starts clean.
  const TempFile temp(build_phi_model(true), "tge_gguf_phi_mprefix.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16, false, false, false, 2);
  TGE_REQUIRE(model != nullptr);

  // Five distinct 16-token prefixes (distinct leading token so no shared run).
  // vocab is 64, so keep tokens in [1,63].
  std::vector<std::vector<int>> prefixes(5, std::vector<int>(16));
  for (int p = 0; p < 5; ++p) {
    for (int i = 0; i < 16; ++i) {
      prefixes[static_cast<std::size_t>(p)][static_cast<std::size_t>(i)] =
          1 + (p * 3 + i) % 60;
    }
    prefixes[static_cast<std::size_t>(p)][0] = p + 1;  // distinct leading token
  }

  for (int p = 0; p < 5; ++p) {
    TGE_REQUIRE(model->prefill(prefixes[static_cast<std::size_t>(p)].data(), 16,
                               0, 0) != nullptr);
  }

  // The last four prefixes remain; the first was LRU-evicted by the fifth.
  TGE_CHECK(model->shared_prefix_len(prefixes[0].data(), 16) < 16);
  for (int p = 1; p < 5; ++p) {
    TGE_CHECK(model->shared_prefix_len(prefixes[static_cast<std::size_t>(p)].data(),
                                       16) == 16);
  }

  // A populated prefix primes a slot; an unknown prefix cannot.
  const std::vector<int> unknown(16, 63);
  TGE_CHECK(model->prime_cache_from_table(1, prefixes[4].data(), 16));
  TGE_CHECK(!model->prime_cache_from_table(1, unknown.data(), 16));
}

TGE_TEST(multiprefix_table_is_per_model_instance) {
  // Regression: the shared-prefix table used to be process-global. A second
  // model loaded in the same process saw (and could prime from) another
  // model's KV rows. Each instance must own an empty table.
  const TempFile temp(build_phi_model(true),
                      "tge_gguf_phi_mprefix_isolation.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> first =
      tge::models::Qwen2::load(temp.path(), error, 16);
  TGE_REQUIRE(first != nullptr);
  std::unique_ptr<tge::models::Qwen2> second =
      tge::models::Qwen2::load(temp.path(), error, 16);
  TGE_REQUIRE(second != nullptr);

  std::vector<int> prefix(16);
  for (int index = 0; index < 16; ++index) {
    prefix[static_cast<std::size_t>(index)] = 1 + index % 60;
  }
  TGE_REQUIRE(first->prefill(prefix.data(), 16, 0) != nullptr);
  TGE_CHECK(first->shared_prefix_len(prefix.data(), 16) == 16);
  TGE_CHECK(second->shared_prefix_len(prefix.data(), 16) == 0);
  TGE_CHECK(!second->prime_cache_from_table(0, prefix.data(), 16));

  TGE_REQUIRE(second->prefill(prefix.data(), 16, 0) != nullptr);
  TGE_CHECK(second->shared_prefix_len(prefix.data(), 16) == 16);
}

TGE_TEST(model_load_honours_planned_session_limit) {
  // Regression: load() asked place() for N sessions but ignored
  // decision.max_sessions and allocated all N KV caches anyway. An impossible
  // session count must fail at load with the plan reason instead of
  // overcommitting memory.
  const TempFile temp(build_phi_model(), "tge_gguf_phi_session_limit.gguf");
  std::string error;
  const std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16, false, false, false,
                               1000000000);
  TGE_CHECK(model == nullptr);
  TGE_CHECK(error.rfind("plan:", 0) == 0);
}

TGE_TEST(config_rejects_out_of_range_integers) {
  // Regression: metadata u64 values narrowed with static_cast<int> could wrap
  // (2^32 + 1 became 1). Out-of-range integers must be rejected.
  const auto put_uint = [](std::vector<std::uint8_t>& out, const char* key,
                           std::uint32_t value) {
    put_string(out, key);
    put_u32(out, 4);  // u32
    put_u32(out, value);
  };
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 7);  // metadata entries
  put_string(out, "general.architecture");
  put_u32(out, 8);
  put_string(out, "qwen2");
  put_string(out, "qwen2.block_count");
  put_u32(out, 10);  // u64
  put_u64(out, (1ULL << 32) + 1ULL);  // truncates to 1 if narrowed
  put_uint(out, "qwen2.embedding_length", 32);
  put_uint(out, "qwen2.feed_forward_length", 16);
  put_uint(out, "qwen2.attention.head_count", 2);
  put_uint(out, "qwen2.attention.head_count_kv", 1);
  put_uint(out, "qwen2.context_length", 16);
  const TempFile temp(out, "tge_gguf_config_range.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  bool threw = false;
  std::string message;
  try {
    (void)tge::models::read_config(file);
  } catch (const std::exception& exception) {
    threw = true;
    message = exception.what();
  }
  TGE_CHECK(threw);
  TGE_CHECK(message.find("out of range") != std::string::npos);
}

TGE_TEST(config_rejects_missing_feed_forward_length) {
  const auto put_uint = [](std::vector<std::uint8_t>& out, const char* key,
                           std::uint32_t value) {
    put_string(out, key);
    put_u32(out, 4);
    put_u32(out, value);
  };
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 6);  // metadata entries
  put_string(out, "general.architecture");
  put_u32(out, 8);
  put_string(out, "qwen2");
  put_uint(out, "qwen2.block_count", 1);
  put_uint(out, "qwen2.embedding_length", 32);
  put_uint(out, "qwen2.attention.head_count", 2);
  put_uint(out, "qwen2.attention.head_count_kv", 1);
  put_uint(out, "qwen2.context_length", 16);
  const TempFile temp(out, "tge_gguf_config_noffn.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  bool threw = false;
  try {
    (void)tge::models::read_config(file);
  } catch (const std::exception&) {
    threw = true;
  }
  TGE_CHECK(threw);
}

TGE_TEST(phi_style_fused_tensors_load) {  // One-block phi3-shaped file: fused attn_qkv (dim + 2*kv_dim rows) and a
  // fused ffn_up (2*ffn rows), all tiny Q8_0 so the load is milliseconds.
  // dim = 32, heads = 2, kv heads = 1 -> head_dim 16, kv_dim 16.
  const TempFile temp(build_phi_model(), "tge_gguf_phi_fused.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16);
  TGE_REQUIRE(model != nullptr);
  TGE_CHECK(error.empty());
  TGE_CHECK(model->config().rms_epsilon == 1e-5F);
  TGE_CHECK(model->config().has_yarn_factors == true);
  TGE_CHECK(model->config().vocab_size == 64);
  TGE_CHECK(model->max_context() == 16);
}

TGE_TEST(phi_model_forward_is_finite_and_deterministic) {
  // First end-to-end forward coverage: prefill plus four decode steps on
  // the zero-weight phi fixture must complete with finite logits, and a
  // reset plus replay must produce identical ids.
  const TempFile temp(build_phi_model(), "tge_gguf_phi_forward.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16);
  TGE_REQUIRE(model != nullptr);
  const int vocab = model->config().vocab_size;
  TGE_REQUIRE(vocab == 64);
  const int prompt[] = {1, 2, 3, 4};
  const float* logits = model->prefill(prompt, 4, 0);
  TGE_REQUIRE(logits != nullptr);
  for (int index = 0; index < vocab; ++index) {
    TGE_CHECK(std::isfinite(logits[index]));
  }
  const int first = tge::models::Qwen2::argmax(logits, vocab);
  std::vector<int> sequence;
  int token = first;
  for (int step = 0; step < 4; ++step) {
    const float* out = model->forward(token, 4 + step);
    TGE_REQUIRE(out != nullptr);
    for (int index = 0; index < vocab; ++index) {
      TGE_CHECK(std::isfinite(out[index]));
    }
    token = tge::models::Qwen2::argmax(out, vocab);
    sequence.push_back(token);
  }
  TGE_REQUIRE(sequence.size() == 4);
  model->reset_cache();
  const float* replay_logits = model->prefill(prompt, 4, 0);
  TGE_REQUIRE(replay_logits != nullptr);
  TGE_CHECK(tge::models::Qwen2::argmax(replay_logits, vocab) == first);
  int replay_token = first;
  for (int step = 0; step < 4; ++step) {
    const float* out = model->forward(replay_token, 4 + step);
    TGE_REQUIRE(out != nullptr);
    TGE_CHECK(tge::models::Qwen2::argmax(out, vocab) == sequence[step]);
    replay_token = sequence[step];
  }
}
TGE_TEST(verify_draft_logits_matches_sequential_forward) {
  // Speculative verification must produce the same next-token predictions and
  // committed KV rows as decoding the drafts one at a time; a mismatch here
  // would make the speculative fast path diverge from baseline output.
  const TempFile temp(build_phi_model(true), "tge_gguf_phi_verify.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> verified =
      tge::models::Qwen2::load(temp.path(), error, 16);
  TGE_REQUIRE(verified != nullptr);
  std::unique_ptr<tge::models::Qwen2> sequential =
      tge::models::Qwen2::load(temp.path(), error, 16);
  TGE_REQUIRE(sequential != nullptr);
  const int vocab = verified->config().vocab_size;
  const int prompt[] = {1, 2, 3, 4};
  TGE_REQUIRE(verified->prefill(prompt, 4, 0) != nullptr);
  TGE_REQUIRE(sequential->prefill(prompt, 4, 0) != nullptr);

  const int feed[] = {5, 6, 7, 8};
  const int rows = 4;
  const float* verify_rows = verified->verify_draft_logits(feed, rows, 4);
  TGE_REQUIRE(verify_rows != nullptr);
  for (int row = 0; row < rows; ++row) {
    const float* sequential_row = sequential->forward(feed[row], 4 + row);
    TGE_REQUIRE(sequential_row != nullptr);
    const float* verify_row =
        verify_rows + static_cast<std::size_t>(row) * vocab;
    TGE_CHECK(tge::models::Qwen2::argmax(verify_row, vocab) ==
              tge::models::Qwen2::argmax(sequential_row, vocab));
    for (int index = 0; index < vocab; ++index) {
      const float difference = std::fabs(verify_row[index] -
                                         sequential_row[index]);
      TGE_CHECK(difference <=
                1e-3F * (1.0F + std::fabs(sequential_row[index])));
    }
  }

  // verify_draft is the argmax view over the same rows.
  int predicted[tge::models::Qwen2::kVerifierMaxRows] = {};
  TGE_CHECK(verified->verify_draft(feed, rows, 4, predicted) == rows);
  const float* rebuilt = verified->verify_draft_logits(feed, rows, 4);
  TGE_REQUIRE(rebuilt != nullptr);
  for (int row = 0; row < rows; ++row) {
    TGE_CHECK(predicted[row] ==
              tge::models::Qwen2::argmax(
                  rebuilt + static_cast<std::size_t>(row) * vocab, vocab));
  }

  // Both paths must have committed identical KV rows: a decode step placed
  // after the verification rows matches one-at-a-time decoding.
  const int next_token = 9;
  const float* verified_next =
      verified->forward(next_token, 4 + rows);
  const float* sequential_next =
      sequential->forward(next_token, 4 + rows);
  TGE_REQUIRE(verified_next != nullptr);
  TGE_REQUIRE(sequential_next != nullptr);
  TGE_CHECK(tge::models::Qwen2::argmax(verified_next, vocab) ==
            tge::models::Qwen2::argmax(sequential_next, vocab));
}

/// Zero-weight one-block phi3-shaped model bytes shared by the load test
/// and the forward smoke test below.
std::vector<std::uint8_t> build_phi_model(bool patterned) {
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);  // "GGUF"
  put_u32(out, 3);
  put_u64(out, 10);  // tensors
  put_u64(out, 11);  // metadata entries (same keys as build_phi_config(16))
  put_string(out, "general.architecture");
  put_u32(out, 8);
  put_string(out, "phi3");
  put_phi_key_u32(out, "phi3.block_count", 1);
  put_phi_key_u32(out, "phi3.embedding_length", 32);
  put_phi_key_u32(out, "phi3.feed_forward_length", 64);
  put_phi_key_u32(out, "phi3.attention.head_count", 2);
  put_phi_key_u32(out, "phi3.attention.head_count_kv", 1);
  put_phi_key_u32(out, "phi3.context_length", 16);
  put_phi_key_f32(out, "phi3.attention.layer_norm_rms_epsilon", 1e-5F);
  put_phi_key_f32(out, "phi3.rope.freq_base", 10000.0F);
  put_phi_key_u32(out, "phi3.rope.dimension_count", 16);
  put_phi_key_u32(out, "tokenizer.ggml.eos_token_id", 32000);

  // Q8_0 rows are 34 bytes per 32 columns; F32 rows are dense.
  struct Entry {
    const char* name;
    bool f32;
    std::uint64_t ne0;
    std::uint64_t ne1;
    std::uint64_t bytes;
  };
  const Entry entries[] = {
      {"token_embd.weight", false, 32, 64, 64 * 34},
      {"output.weight", false, 32, 64, 64 * 34},
      {"output_norm.weight", true, 32, 0, 32 * 4},
      {"blk.0.attn_norm.weight", true, 32, 0, 32 * 4},
      {"blk.0.ffn_norm.weight", true, 32, 0, 32 * 4},
      {"blk.0.attn_qkv.weight", false, 32, 64, 64 * 34},
      {"blk.0.attn_output.weight", false, 32, 32, 32 * 34},
      {"blk.0.ffn_up.weight", false, 32, 128, 128 * 34},
      {"blk.0.ffn_down.weight", false, 64, 32, 32 * 68},
      {"rope_factors_short.weight", true, 8, 0, 8 * 4},
  };
  std::uint64_t offset = 0;
  for (const Entry& entry : entries) {
    if (entry.f32) {
      put_tensor_f32(out, entry.name, entry.ne0, offset);
    } else {
      put_tensor(out, entry.name, 2, entry.ne0, entry.ne1, 8, offset);
    }
    offset += (entry.bytes + 31) / 32 * 32;
  }
  while (out.size() % 32 != 0) {
    out.push_back(0);
  }
  if (!patterned) {
    for (std::uint64_t index = 0; index < offset; ++index) {
      out.push_back(0);
    }
    return out;
  }
  std::uint32_t state = 0x9E3779B9u;
  const auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };
  for (const Entry& entry : entries) {
    const std::size_t start = out.size();
    if (entry.f32) {
      const int count = static_cast<int>(entry.bytes / 4);
      const bool rope = std::strcmp(entry.name, "rope_factors_short.weight") == 0;
      for (int index = 0; index < count; ++index) {
        const float value = rope ? 1.0F : 0.5F + 0.05F * (index % 7);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        put_u32(out, bits);
      }
    } else {
      const int blocks = static_cast<int>(entry.bytes / 34);
      for (int block = 0; block < blocks; ++block) {
        out.push_back(0x00);  // fp16 scale 0x2C00 = 0.0625, little endian
        out.push_back(0x2C);
        for (int quant = 0; quant < 32; ++quant) {
          const int value = static_cast<int>((next() >> 24) % 17) - 8;
          out.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(value)));
        }
      }
    }
    while ((out.size() - start) % 32 != 0) {
      out.push_back(0);
    }
  }
  return out;
}


/// Q4_K sibling of build_phi_model: same fused phi3 layout at dim=256
/// (K-quant rows must be a multiple of 256 columns), patterned fill only.
/// Exists for the forward_batch occupancy test below: with zero or Q8_0
/// weights the integer-batch dispatch divergence is invisible.
std::vector<std::uint8_t> build_phi_q4k_model() {
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);  // "GGUF"
  put_u32(out, 3);
  put_u64(out, 10);  // tensors
  put_u64(out, 11);  // metadata entries (same keys as build_phi_model)
  put_string(out, "general.architecture");
  put_u32(out, 8);
  put_string(out, "phi3");
  put_phi_key_u32(out, "phi3.block_count", 1);
  put_phi_key_u32(out, "phi3.embedding_length", 256);
  put_phi_key_u32(out, "phi3.feed_forward_length", 256);
  put_phi_key_u32(out, "phi3.attention.head_count", 2);
  put_phi_key_u32(out, "phi3.attention.head_count_kv", 1);
  put_phi_key_u32(out, "phi3.context_length", 16);
  put_phi_key_f32(out, "phi3.attention.layer_norm_rms_epsilon", 1e-5F);
  put_phi_key_f32(out, "phi3.rope.freq_base", 10000.0F);
  put_phi_key_u32(out, "phi3.rope.dimension_count", 128);  // head_dim
  put_phi_key_u32(out, "tokenizer.ggml.eos_token_id", 32000);

  // Q4_K rows are 144 bytes per 256 columns; F32 rows are dense.
  struct Entry {
    const char* name;
    bool f32;
    std::uint64_t ne0;
    std::uint64_t ne1;
    std::uint64_t bytes;
  };
  const Entry entries[] = {
      {"token_embd.weight", false, 256, 64, 64 * 144},
      {"output.weight", false, 256, 64, 64 * 144},
      {"output_norm.weight", true, 256, 0, 256 * 4},
      {"blk.0.attn_norm.weight", true, 256, 0, 256 * 4},
      {"blk.0.ffn_norm.weight", true, 256, 0, 256 * 4},
      {"blk.0.attn_qkv.weight", false, 256, 512, 512 * 144},
      {"blk.0.attn_output.weight", false, 256, 256, 256 * 144},
      {"blk.0.ffn_up.weight", false, 256, 512, 512 * 144},
      {"blk.0.ffn_down.weight", false, 256, 256, 256 * 144},
      {"rope_factors_short.weight", true, 8, 0, 8 * 4},
  };
  std::uint64_t offset = 0;
  for (const Entry& entry : entries) {
    if (entry.f32) {
      put_tensor_f32(out, entry.name, entry.ne0, offset);
    } else {
      put_tensor(out, entry.name, 2, entry.ne0, entry.ne1, 12, offset);
    }
    offset += (entry.bytes + 31) / 32 * 32;
  }
  while (out.size() % 32 != 0) {
    out.push_back(0);
  }
  std::uint32_t state = 0x9E3779B9u;
  const auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };
  for (const Entry& entry : entries) {
    const std::size_t start = out.size();
    if (entry.f32) {
      const int count = static_cast<int>(entry.bytes / 4);
      const bool rope = std::strcmp(entry.name, "rope_factors_short.weight") == 0;
      for (int index = 0; index < count; ++index) {
        const float value = rope ? 1.0F : 0.5F + 0.05F * (index % 7);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        put_u32(out, bits);
      }
    } else {
      // Q4_K block (144 B / 256 elems): d and dmin as fp16 0.0625, then
      // 140 patterned bytes. Random scale bytes unpack to bounded
      // scale/min in [0,63], so every dequantized value stays finite.
      const int blocks = static_cast<int>(entry.bytes / 144);
      for (int block = 0; block < blocks; ++block) {
        out.push_back(0x00);  // fp16 0x2C00 = 0.0625, little endian
        out.push_back(0x2C);
        out.push_back(0x00);
        out.push_back(0x2C);
        for (int index = 0; index < 140; ++index) {
          out.push_back(static_cast<std::uint8_t>(next() >> 24));
        }
      }
    }
    while ((out.size() - start) % 32 != 0) {
      out.push_back(0);
    }
  }
  return out;
}

TGE_TEST(forward_batch_integer_q4k_occupancy_invariant) {
  // Wave-122 regression: under set_batch_integer(true) the integer
  // kernels were gated on tokens > 1, so a solo row (count==1, e.g. the
  // bench-continuous tail) silently took the float dequant path while
  // the same row in a >=2 batch took integer Q8_K - occupancy-dependent
  // logits (the LEAK class). The same token at the same position in the
  // same slot must be bit-identical alone or batched.
  const TempFile temp(build_phi_q4k_model(), "tge_gguf_phi_q4k_occ.gguf");
  std::string error;
  std::unique_ptr<tge::models::Qwen2> model =
      tge::models::Qwen2::load(temp.path(), error, 16, false, false, false, 2);
  TGE_REQUIRE(model != nullptr);
  TGE_REQUIRE(model->kq8_effective());
  model->set_kq8(true);
  model->set_batch_integer(true);
  TGE_CHECK(model->batch_integer());
  const int vocab = model->config().vocab_size;
  TGE_REQUIRE(vocab == 64);
  int solo_token[] = {7};
  int solo_pos[] = {0};
  int solo_seq[] = {0};
  const float* solo = model->forward_batch(solo_token, solo_pos, 1, solo_seq);
  TGE_REQUIRE(solo != nullptr);
  const std::vector<float> solo_copy(solo, solo + vocab);
  model->reset_cache(0);
  int pair_tokens[] = {7, 9};
  int pair_pos[] = {0, 0};
  int pair_seq[] = {0, 1};
  const float* batched =
      model->forward_batch(pair_tokens, pair_pos, 2, pair_seq);
  TGE_REQUIRE(batched != nullptr);
  for (int index = 0; index < vocab; ++index) {
    TGE_CHECK(std::isfinite(solo_copy[static_cast<std::size_t>(index)]));
    TGE_CHECK(solo_copy[static_cast<std::size_t>(index)] ==
              batched[index]);
  }
  // Anti-vacuity: the row is real signal, not a constant/zero row.
  TGE_CHECK(solo_copy[0] != 0.0F);
  TGE_CHECK(solo_copy[0] != solo_copy[1]);
}

namespace {

/// A seven-piece SentencePiece vocabulary with hand-picked merge ranks:
/// 0 "a", 1 "b", 2 "ab", 3 U+2581, 4 U+2581+"a", 5 "<0x63>" (byte 'c'),
/// 6 "control" (CONTROL). No merges table: that absence is what selects
/// SPM mode for a "llama"-model file. Scores are merge ranks (higher merges
/// earlier), exactly as llama.cpp reads them.
std::vector<std::uint8_t> build_spm_vocab(
    const std::array<float, 7>& scores = {1.0F, 1.0F, 2.5F, 0.5F, 3.0F, -5.0F,
                                          0.0F}) {
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);  // "GGUF"
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 4);  // metadata entries

  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);  // array
  put_u32(out, 8);  // of strings
  put_u64(out, 7);
  put_string(out, "a");
  put_string(out, "b");
  put_string(out, "ab");
  put_string(out, "\xE2\x96\x81");  // U+2581
  put_string(out, "\xE2\x96\x81"
                  "a");
  put_string(out, "<0x63>");
  put_string(out, "control");

  put_string(out, "tokenizer.ggml.scores");
  put_u32(out, 9);  // array
  put_u32(out, 6);  // of f32
  put_u64(out, 7);
  for (const float score : scores) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &score, sizeof(bits));
    put_u32(out, bits);
  }

  put_string(out, "tokenizer.ggml.token_type");
  put_u32(out, 9);  // array
  put_u32(out, 5);  // of int32
  put_u64(out, 7);
  for (const std::uint32_t type : {0u, 0u, 0u, 0u, 0u, 0u, 3u}) {
    put_u32(out, type);
  }

  put_string(out, "tokenizer.ggml.model");
  put_u32(out, 8);  // string
  put_string(out, "llama");
  return out;
}

}  // namespace

TGE_TEST(spm_selects_the_best_scoring_path) {
  const TempFile temp(build_spm_vocab(), "tge_gguf_spm.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);
  TGE_REQUIRE(tokenizer->spm());

  // "a" normalizes to U+2581+"a": the pair merges on its rank (3.0) and
  // the fused piece wins.
  const std::vector<int> fused = tokenizer->encode("a");
  TGE_REQUIRE(fused == std::vector<int>({4}));

  // "ab" normalizes to U+2581+"ab": "U+2581"+"a" (3.0) outranks "ab"
  // (2.5), so the prefix fuses first and the trailing "b" stands alone.
  const std::vector<int> split = tokenizer->encode("ab");
  TGE_REQUIRE(split == std::vector<int>({4, 1}));

  // "c" has no piece: U+2581 by merge, then the 0x63 byte fallback.
  const std::vector<int> byte = tokenizer->encode("c");
  TGE_REQUIRE(byte == std::vector<int>({3, 5}));

  // U+2581 reads back as a space; the byte piece reads back as its byte.
  TGE_CHECK(tokenizer->decode({4}) == " a");
  TGE_CHECK(tokenizer->decode({3, 5}) == " c");
}

TGE_TEST(spm_encoder_does_not_truncate_at_embedded_nul) {
  // Regression: next_codepoint returns 0 for a NUL byte as well as for the
  // end of the string; the SPM symbol splitter stopped there and silently
  // dropped the rest of the prompt.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 3);  // metadata entries
  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);  // array of strings
  put_u32(out, 8);
  put_u64(out, 4);
  put_string(out, "a");
  put_string(out, "b");
  put_string(out, "\xE2\x96\x81");  // U+2581
  put_string(out, "<0x00>");
  put_string(out, "tokenizer.ggml.scores");
  put_u32(out, 9);  // array of f32
  put_u32(out, 6);
  put_u64(out, 4);
  for (int index = 0; index < 4; ++index) {
    const float score = 0.0F;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &score, sizeof(bits));
    put_u32(out, bits);
  }
  put_string(out, "tokenizer.ggml.model");
  put_u32(out, 8);  // string
  put_string(out, "llama");
  const TempFile temp(out, "tge_gguf_spm_nul.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);
  TGE_REQUIRE(tokenizer->spm());
  const std::string input("a\0b", 3);
  const std::vector<int> ids = tokenizer->encode(input);
  TGE_CHECK(ids == std::vector<int>({2, 0, 3, 1}));
  TGE_CHECK(tokenizer->decode(ids) == std::string(" a\0b", 4));
}

TGE_TEST(spm_preserves_merge_and_byte_fallback_sequences) {
  // Expected IDs are from the pre-optimization encoder. Include repeated
  // merges, score ties, byte fallback, spaces, and literal control tokens.
  for (const bool ties : {false, true}) {
    const TempFile temp(ties ? build_spm_vocab({1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f})
                             : build_spm_vocab(), "tge_gguf_spm_sequences.gguf");
    const tge::gguf::File file = tge::gguf::File::open(temp.path());
    std::string error;
    const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
    TGE_REQUIRE(tokenizer != nullptr);
    TGE_CHECK(tokenizer->encode("ababa") == std::vector<int>({4, 1, 2, 0}));
    TGE_CHECK(tokenizer->encode("a b c") == std::vector<int>({4, 3, 1, 3, 5}));
    TGE_CHECK(tokenizer->encode("abababab") == std::vector<int>({4, 1, 2, 2, 2}));
    TGE_CHECK(tokenizer->encode("a  ab") == std::vector<int>({4, 3, 4, 1}));
    TGE_CHECK(tokenizer->encode("abcontrolab") == std::vector<int>({4, 1, 6, 4, 1}));
    TGE_CHECK(tokenizer->encode("cccc") == std::vector<int>({3, 5, 5, 5, 5}));
  }
}

TGE_TEST(spm_missing_byte_piece_fails_loudly) {
  // Regression: bytes without a byte piece were silently dropped from the
  // SPM emit loop. This fixture has a byte piece only for 'c', so "d"
  // must fail loudly instead of encoding as a bare word joiner.
  const TempFile temp(build_spm_vocab(), "tge_gguf_spm_nobyte.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);
  bool threw = false;
  try {
    (void)tokenizer->encode("d");
  } catch (...) {
    threw = true;
  }
  TGE_CHECK(threw);
  bool threw_plain = false;
  try {
    (void)tokenizer->encode("d", false);
  } catch (...) {
    threw_plain = true;
  }
  TGE_CHECK(threw_plain);
}

TGE_TEST(spm_rejects_nonfinite_scores) {
  // Regression: a NaN rank silently broke the best-first merge order (NaN
  // loses every comparison). The load must fail instead.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const TempFile temp(build_spm_vocab({1.0F, nan, 2.5F, 0.5F, 3.0F, -5.0F,
                                       0.0F}),
                    "tge_gguf_spm_nanscore.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
  TGE_CHECK(tokenizer == nullptr);
  TGE_CHECK(!error.empty());
}

TGE_TEST(spm_never_matches_special_pieces_by_score) {
  const TempFile temp(build_spm_vocab(), "tge_gguf_spm_ctl.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);

  // The literal control pass still reaches the CONTROL id from text.
  const std::vector<int> literal = tokenizer->encode("control");
  TGE_REQUIRE(literal == std::vector<int>({6}));

  // But user content must not forge it: without the literal pass the long
  // high-scoring-looking piece stays unreachable. This miniature vocabulary
  // has no byte pieces for "ontrol", so the plain path now fails loudly
  // instead of returning a silently partial id list.
  bool threw_raw = false;
  try {
    (void)tokenizer->encode("control", false);
  } catch (...) {
    threw_raw = true;
  }
  TGE_CHECK(threw_raw);
}

TGE_TEST(bpe_files_do_not_arm_spm) {
  // The merge-table test above builds a GPT-2-style vocabulary; it must
  // keep the merge path even though the coverage below reuses its builder.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);  // "GGUF"
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 2);  // metadata entries
  put_string(out, "tokenizer.ggml.tokens");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, 1);
  put_string(out, "a");
  put_string(out, "tokenizer.ggml.merges");
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, 0);
  const TempFile temp(out, "tge_gguf_nomerge.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  std::string error;
  const auto tokenizer = tge::models::Tokenizer::from_gguf(file, error);
  TGE_REQUIRE(tokenizer != nullptr);
  // Empty merges array: still BPE (the SPM trigger needs a "llama" model
  // AND no merges at all).
  TGE_CHECK(!tokenizer->spm());
}

TGE_TEST(gguf_rejects_unknown_value_type) {
  // Regression: read_scalar had no default case, so an unknown metadata
  // type id returned a default Value without consuming bytes, desyncing
  // the cursor instead of failing loudly.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);  // "GGUF"
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 1);  // metadata entries
  put_string(out, "x");
  put_u32(out, 99);  // unknown value type
  TGE_CHECK(open_throws(out, "tge_gguf_badtype.gguf"));
}

TGE_TEST(gguf_rejects_shape_overflow) {
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);  // "GGUF"
  put_u32(out, 3);
  put_u64(out, 1);  // tensors
  put_u64(out, 0);  // metadata entries
  put_string(out, "w");
  put_u32(out, 2);                  // rank
  put_u64(out, 0x100000000ULL);     // ne0
  put_u64(out, 0x100000000ULL);     // ne1
  put_u32(out, 8);                  // Q8_0
  put_u64(out, 0);                  // offset
  TGE_CHECK(open_throws(out, "tge_gguf_overflow.gguf"));
}

TGE_TEST(gguf_get_string_distinguishes_empty_from_missing) {
  // Regression: get_string returned the fallback for a present-but-empty
  // value, so callers could not tell "" from absent.
  std::vector<std::uint8_t> out;
  put_u32(out, 0x46554747u);  // "GGUF"
  put_u32(out, 3);
  put_u64(out, 0);  // tensors
  put_u64(out, 1);  // metadata entries
  put_string(out, "k");
  put_u32(out, 8);  // string
  put_string(out, "");
  const TempFile temp(out, "tge_gguf_emptystr.gguf");
  const tge::gguf::File file = tge::gguf::File::open(temp.path());
  TGE_CHECK(file.get_string("k", "FB") == "");
  TGE_CHECK(file.get_string("missing", "FB") == "FB");
}
