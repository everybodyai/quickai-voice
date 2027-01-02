#include "mithi.h"
#include "mithi_tables.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <unordered_map>

#include <espeak-ng/speak_lib.h>
#include <onnxruntime_cxx_api.h>

namespace {

using Text = std::u32string;

// ---------------------------------------------------------------- letters

Text letters(const std::string & s) {
    Text out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const int more = c < 0x80 ? 0 : c >> 5 == 6 ? 1 : c >> 4 == 14 ? 2 : c >> 3 == 30 ? 3 : -1;
        if (more < 0 || i + static_cast<size_t>(more) >= s.size()) {
            i++;
            continue;
        }
        char32_t v = more == 0 ? c : c & (0x3f >> more);
        for (int k = 1; k <= more; k++) {
            v = v << 6 | (static_cast<unsigned char>(s[i + static_cast<size_t>(k)]) & 0x3f);
        }
        out += v;
        i += static_cast<size_t>(more) + 1;
    }
    return out;
}

std::string utf8(const Text & t) {
    std::string out;
    for (char32_t c : t) {
        if (c < 0x80) {
            out += static_cast<char>(c);
        } else if (c < 0x800) {
            out += static_cast<char>(0xc0 | c >> 6);
            out += static_cast<char>(0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
            out += static_cast<char>(0xe0 | c >> 12);
            out += static_cast<char>(0x80 | (c >> 6 & 0x3f));
            out += static_cast<char>(0x80 | (c & 0x3f));
        } else {
            out += static_cast<char>(0xf0 | c >> 18);
            out += static_cast<char>(0x80 | (c >> 12 & 0x3f));
            out += static_cast<char>(0x80 | (c >> 6 & 0x3f));
            out += static_cast<char>(0x80 | (c & 0x3f));
        }
    }
    return out;
}

void replace(Text & t, const Text & from, const Text & to) {
    for (size_t at = 0; (at = t.find(from, at)) != Text::npos; at += to.size()) {
        t.replace(at, from.size(), to);
    }
}

bool is_space(char32_t c) { return c == ' ' || (c >= 9 && c <= 13) || c == 0xa0 || (c >= 0x2000 && c <= 0x200a); }
bool is_latin(char32_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
// 0 to 9, also as the scripts of India write them
bool is_digit(char32_t c) { return (c >= '0' && c <= '9') || (c >= 0x900 && c < 0xd80 && (c & 0x7f) >= 0x66 && (c & 0x7f) <= 0x6f); }
bool is_mark(char32_t c) { return Text(U",.!?;:—…\"“”()").find(c) != Text::npos; }

std::vector<Text> words_in(const Text & t) {
    std::vector<Text> out;
    bool in_word = false;
    for (char32_t c : t) {
        if (is_space(c)) {
            in_word = false;
        } else if (in_word) {
            out.back() += c;
        } else {
            out.emplace_back(1, c);
            in_word = true;
        }
    }
    return out;
}

// What is read out of a text: its spaces one each, and nothing in it that espeak-ng stumbles over.
Text made_plain(const std::string & utf8_text, const std::string & language) {
    Text t;
    for (const Text & w : words_in(letters(utf8_text))) {
        t += (t.empty() ? U"" : U" ") + w;
    }
    if (language == "or") {
        replace(t, U"\u0b71", U"\u0b2c");  // espeak-ng spells words with this letter
    }
    // two vowel signs in a row, as old fonts were typed
    static const std::pair<const char32_t *, const char32_t *> SIGNS[] = {
        {U"\u093e\u0945", U"\u0949"}, {U"\u0945\u093e", U"\u0949"}, {U"\u093e\u0947", U"\u094b"},
        {U"\u0947\u093e", U"\u094b"}, {U"\u093e\u0948", U"\u094c"}, {U"\u0948\u093e", U"\u094c"}};
    for (const auto & s : SIGNS) {
        replace(t, s.first, s.second);
    }
    Text out;
    for (size_t i = 0; i < t.size(); i++) {
        const char32_t c = t[i];
        const auto sign = [](char32_t x) { return x >= 0x93e && x <= 0x94c; };
        if (sign(c) && !out.empty() && sign(out.back())) {
            continue;
        }
        if (c == 0x964 || c == 0x965) {  // danda
            out += U'.';
        } else if (c == '-' || c == 0x2013) {
            out += U' ';
        } else if (c == '\'' || c == 0x2019) {
            if (i > 0 && i + 1 < t.size() && is_latin(t[i - 1]) && is_latin(t[i + 1])) {
                out += U'\'';
            }
        } else {
            out += c;
        }
    }
    return out;
}

// A text at its punctuation: what is between two marks, and each mark by itself. "3.5" and "10:30" stay whole.
std::vector<Text> at_marks(const Text & t) {
    std::vector<Text> out(1);
    for (size_t i = 0; i < t.size(); i++) {
        const bool in_number = (t[i] == '.' || t[i] == ',' || t[i] == ':') && i > 0 && i + 1 < t.size() &&
                               is_digit(t[i - 1]) && is_digit(t[i + 1]);
        if (is_mark(t[i]) && !in_number) {
            out.emplace_back(1, t[i]);
            out.emplace_back();
        } else {
            out.back() += t[i];
        }
    }
    return out;
}

std::basic_string<ORTCHAR_T> path_of(const std::string & s) {
#ifdef _WIN32
    const Text t = letters(s);
    std::wstring out;
    for (char32_t c : t) {
        if (c >= 0x10000) {
            out += static_cast<wchar_t>(0xd800 + ((c - 0x10000) >> 10));
            out += static_cast<wchar_t>(0xdc00 + ((c - 0x10000) & 0x3ff));
        } else {
            out += static_cast<wchar_t>(c);
        }
    }
    return out;
#else
    return s;
#endif
}

// ---------------------------------------------------------------- how words sound: espeak-ng

// espeak-ng is one for the whole program: a voice may be loaded while another makes a sentence
std::mutex espeak_mu;

Text spoken(const Text & text, const std::string & voice) {
    std::lock_guard<std::mutex> lock(espeak_mu);
    if (espeak_SetVoiceByName(voice.c_str()) != EE_OK) {
        throw std::runtime_error("espeak-ng's data has no " + voice);
    }
    const std::string bytes = utf8(text);
    const void * rest = bytes.c_str();
    std::string got;
    // IPA, with ^ between the letters of one sound
    const int mode = 0x02 | 0x80 | '^' << 8;
    while (rest) {
        const char * part = espeak_TextToPhonemes(&rest, espeakCHARS_UTF8, mode);
        if (part && *part) {
            got += got.empty() ? "" : " ";
            got += part;
        }
    }
    Text t, out;
    bool flag = false;
    for (char32_t c : letters(got)) {  // "(en)": a word of another language
        if (c == '(' || c == ')') {
            flag = c == '(';
        } else if (!flag && c != '_' && c != 0x200d && c != 0x200c) {
            t += c;
        }
    }
    for (const Text & w : words_in(t)) {
        out += (out.empty() ? U"" : U" ") + w;
    }
    return out;
}

using Changes = std::vector<std::pair<Text, Text>>;

// The sounds of Kokoro's alphabet for espeak-ng's, as misaki writes them (Apache-2.0).
Text of_india(Text t, const std::string & language) {
    static const Changes TO = {{U"a^ɪ", U"I"}, {U"a^ʊ", U"W"}, {U"d^z", U"ʣ"}, {U"d^ʒ", U"ʤ"}, {U"e^ɪ", U"A"},
                               {U"o^ʊ", U"O"}, {U"s^s", U"S"}, {U"t^s", U"ʦ"}, {U"t^ʃ", U"ʧ"}, {U"ɔ^ɪ", U"Y"},
                               {U"ə^ʊ", U"Q"}, {U"^", U""},    {U"-", U""}};
    for (const auto & c : TO) {
        replace(t, c.first, c.second);
    }
    if (language == "bn") {
        // what begins with it, as the espeak-ng it was taught with said it
        replace(t, U"ˈæ", U"ˈe");
        replace(t, U"ˌæ", U"ˌe");
    }
    if (language == "hi") {
        replace(t, U"r.", U"ɽ");
        replace(t, U".", U"");
    }
    return t;
}

Text of_english(Text t) {
    static const Changes TO = {
        {U"ʔˌn\u0329", U"ʔn"}, {U"ʔn\u0329", U"ʔn"}, {U"a^ɪ", U"I"},  {U"a^ʊ", U"W"}, {U"d^ʒ", U"ʤ"}, {U"e^ɪ", U"A"},
        {U"t^ʃ", U"ʧ"},        {U"ɔ^ɪ", U"Y"},       {U"ə^l", U"ᵊl"}, {U"ʲo", U"jo"}, {U"ʲə", U"jə"}, {U"e", U"A"},
        {U"ʲ", U""},           {U"ɚ", U"əɹ"},        {U"r", U"ɹ"},    {U"x", U"k"},   {U"ç", U"k"},   {U"ɐ", U"ə"},
        {U"ɬ", U"l"},          {U"\u0303", U""},     {U"n\u0329", U"ᵊn"}, {U"l\u0329", U"ᵊl"}, {U"\u0329", U""},
        {U"o^ʊ", U"O"},        {U"ɜːɹ", U"ɜɹ"},      {U"ɜː", U"ɜɹ"},  {U"ɪə", U"iə"}, {U"ː", U""},    {U"o", U"ɔ"},
        {U"ɾ", U"T"},          {U"ʔ", U"t"},         {U"^", U""}};
    for (const auto & c : TO) {
        replace(t, c.first, c.second);
    }
    return t;
}

// ---------------------------------------------------------------- pieces of words: SentencePiece's unigram model

class Pieces {
public:
    explicit Pieces(const std::string & file) {
        std::ifstream in(path_of(file), std::ios::binary);
        const std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        size_t at = 0;
        int id = 0;
        float least = 0;
        while (at < all.size()) {
            const uint64_t key = number(all, at);
            if (key != (1 << 3 | 2)) {  // what is no piece
                skip(all, at, key);
                continue;
            }
            const size_t size = static_cast<size_t>(number(all, at)), end = at + size;
            if (size > all.size() - at) {
                throw std::runtime_error("spiece.model is damaged");
            }
            std::string piece;
            float score = 0;
            uint64_t type = 1;
            while (at < end) {
                const uint64_t k = number(all, at);
                if (k == (1 << 3 | 2)) {
                    const size_t n = static_cast<size_t>(number(all, at));
                    if (n > end - at) {
                        throw std::runtime_error("spiece.model is damaged");
                    }
                    piece = all.substr(at, n);
                    at += n;
                } else if (k == (2 << 3 | 5) && at + 4 <= end) {
                    std::memcpy(&score, all.data() + at, 4);
                    at += 4;
                } else if (k == (3 << 3 | 0)) {
                    type = number(all, at);
                } else {
                    skip(all, at, k);
                }
            }
            if (type == 2) {
                unknown = id;
            } else if (type == 1) {
                known.emplace(piece, std::make_pair(id, score));
                least = std::min(least, score);
                longest = std::max(longest, piece.size());
            }
            id++;
        }
        if (known.empty()) {
            throw std::runtime_error("spiece.model is damaged");
        }
        unknown_score = least - 10;
    }

    // The likeliest way to put a word together.
    std::vector<int64_t> of(const Text & word) const {
        const std::string s = utf8(U"\u2581" + word);
        struct Best { float score; size_t from; int id; };
        std::vector<Best> best(s.size() + 1, {-std::numeric_limits<float>::infinity(), 0, -1});
        best[0].score = 0;
        const auto starts = [&](size_t i) { return i == s.size() || (static_cast<unsigned char>(s[i]) & 0xc0) != 0x80; };
        for (size_t i = 0; i < s.size(); i++) {
            if (!starts(i)) {
                continue;
            }
            bool one = false;
            size_t n = 1;
            while (!starts(i + n)) {
                n++;
            }
            for (size_t e = i + 1; e <= std::min(s.size(), i + longest); e++) {
                if (!starts(e)) {
                    continue;
                }
                auto it = known.find(s.substr(i, e - i));
                if (it != known.end()) {
                    one |= e == i + n;
                    const float score = best[i].score + it->second.second;
                    if (score > best[e].score) {
                        best[e] = {score, i, it->second.first};
                    }
                }
            }
            if (!one && best[i].score + unknown_score > best[i + n].score) {
                best[i + n] = {best[i].score + unknown_score, i, unknown};
            }
        }
        std::vector<int64_t> out;
        for (size_t e = s.size(); e > 0; e = best[e].from) {
            if (best[e].id != unknown || out.empty() || out.back() != unknown) {  // unknown ones in a row are one
                out.push_back(best[e].id);
            }
        }
        std::reverse(out.begin(), out.end());
        return out;
    }

private:
    static uint64_t number(const std::string & s, size_t & at) {
        uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (at >= s.size()) {
                break;
            }
            const unsigned char c = static_cast<unsigned char>(s[at++]);
            v |= static_cast<uint64_t>(c & 0x7f) << shift;
            if (c < 0x80) {
                return v;
            }
        }
        throw std::runtime_error("spiece.model is damaged");
    }

    static void skip(const std::string & s, size_t & at, uint64_t key) {
        uint64_t n = 0;
        switch (key & 7) {
            case 0: number(s, at); return;
            case 1: n = 8; break;
            case 2: n = number(s, at); break;
            case 5: n = 4; break;
            default: throw std::runtime_error("spiece.model is damaged");
        }
        if (n > s.size() - at) {
            throw std::runtime_error("spiece.model is damaged");
        }
        at += static_cast<size_t>(n);
    }

    std::unordered_map<std::string, std::pair<int, float>> known;
    size_t longest = 0;
    int unknown = 1;
    float unknown_score = 0;
};

// A word as the model of the pieces was taught them: small letters, without what is put on or under one.
Text bare(const Text & word) {
    static const auto PLAIN = [] {
        std::unordered_map<char32_t, const char32_t *> m;
        for (const auto & p : mithi_tables::PLAIN) {
            m.emplace(p.from, p.to);
        }
        return m;
    }();
    Text out;
    const auto add = [&](char32_t c) {
        if (!out.empty() && c >= 0x900 && c < 0xd80) {
            for (const auto & p : mithi_tables::PAIRS) {
                if (p.first == out.back() && p.second == c) {
                    out.back() = p.one;
                    return;
                }
            }
        }
        out += c;
    };
    for (char32_t c : word) {
        if ((c >= 0x200b && c <= 0x200f) || c == 0x2060 || c == 0xfeff || c == 0xad) {  // not to be seen
            continue;
        }
        const auto it = PLAIN.find(c);
        if (it != PLAIN.end()) {
            for (int i = 0; i < 3 && it->second[i]; i++) {
                add(it->second[i]);
            }
        } else {
            add(c >= 'A' && c <= 'Z' ? c + 32 : c);
        }
    }
    return out;
}

// ---------------------------------------------------------------- numbers of the model (mithi_tts.prosody)

enum { DUR, VOICED, UV0, UV1, PITCH, ENERGY = 9, BREATHES = 12, CODES = 13 };
const int PITCHES = 5, ENERGIES = 3;
const float PITCH_LOW = -10.0f, PITCH_STEP = 0.5f, ENERGY_LOW = -6.0f, ENERGY_STEP = 0.25f;
const int64_t FIRST_PITCH = 20, FIRST_ENERGY = 24;
const float PITCH_SHIFT = 0.6f;     // semitones, config.json
const int64_t EDGE = 2;             // the most silence before and after
const int64_t SPACE = 16, BREATH = 7;
const size_t LONGEST = 400;         // sounds read at once
const size_t STYLES = 510;          // of a voice, by how long what it says is
const int64_t STYLE = 128;
const int64_t WORD = 768;

bool is_pause(int64_t sound) {
    return sound == SPACE || (sound >= 1 && sound <= 6) || sound == 9 || sound == 10;
}
bool is_mark_sound(int64_t sound) { return sound >= 1 && sound <= 15 && sound != BREATH; }

const char * const LANGUAGES[] = {"hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"};
// as the writer knows them
const char * const VOICES[] = {"satvik",  "charvi",  "ahana", "vaidehi", "malini",
                               "jahnavi", "anirban", "nakul", "vasant",  "siddhant"};

// `n` values on the line through `points`, which are in the middle of equal parts
void line(const float * points, int count, size_t n, float * out) {
    for (size_t i = 0; i < n; i++) {
        float at = (static_cast<float>(i) + 0.5f) * static_cast<float>(count) / static_cast<float>(n) - 0.5f;
        at = std::min(std::max(at, 0.0f), static_cast<float>(count - 1));
        const int a = std::min(static_cast<int>(at), count - 2);
        out[i] = points[a] + (points[a + 1] - points[a]) * (at - static_cast<float>(a));
    }
}

Ort::Env & environment() {
    static Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "mithi");
    return env;
}

// The voices' styles, out of voices.safetensors: 16-bit brain floats.
std::vector<float> styles(const std::string & file) {
    std::ifstream in(path_of(file), std::ios::binary);
    const std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    uint64_t head = 0;
    if (all.size() > 8) {
        std::memcpy(&head, all.data(), 8);
    }
    if (head == 0 || head > all.size() - 8) {
        throw std::runtime_error("voices.safetensors is damaged");
    }
    const std::string about = all.substr(8, static_cast<size_t>(head));
    const size_t each = STYLES * 2 * static_cast<size_t>(STYLE);
    std::vector<float> out;
    for (const char * voice : VOICES) {
        const size_t name = about.find(std::string("\"") + voice + "\"");
        const size_t at = name == std::string::npos ? name : about.find("\"data_offsets\":[", name);
        const uint64_t from = at == std::string::npos ? all.size() : 8 + head + std::strtoull(about.c_str() + at + 16, nullptr, 10);
        if (from > all.size() || each * 2 > all.size() - from) {
            throw std::runtime_error("voices.safetensors is damaged");
        }
        // the first half of each is how it sounds; the other is for Kokoro's own melody, which isn't used
        for (size_t length = 0; length < STYLES; length++) {
            for (size_t i = 0; i < static_cast<size_t>(STYLE); i++) {
                uint16_t half;
                std::memcpy(&half, all.data() + from + (length * 2 * static_cast<size_t>(STYLE) + i) * 2, 2);
                const uint32_t bits = static_cast<uint32_t>(half) << 16;
                float v;
                std::memcpy(&v, &bits, 4);
                out.push_back(v);
            }
        }
    }
    return out;
}

// old2new.npy: the pieces' numbers in the model, which has only those its languages use
std::vector<int64_t> numbers(const std::string & file) {
    std::ifstream in(path_of(file), std::ios::binary);
    const std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    uint16_t head = 0;
    if (all.size() > 10) {
        std::memcpy(&head, all.data() + 8, 2);
    }
    const size_t from = 10 + static_cast<size_t>(head);
    if (head == 0 || from >= all.size() || (all.size() - from) % 8 || all.find("'<i8'") > from) {
        throw std::runtime_error("old2new.npy is damaged");
    }
    std::vector<int64_t> out((all.size() - from) / 8);
    std::memcpy(out.data(), all.data() + from, out.size() * 8);
    return out;
}

}  // namespace

// ---------------------------------------------------------------- the model

struct Mithi::Inside {
    std::string language;
    int64_t language_id = 0;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Session words{nullptr}, read{nullptr}, write{nullptr}, speak{nullptr};
    std::unique_ptr<Pieces> pieces;
    std::vector<int64_t> renumbered;
    std::vector<float> style;
    std::unordered_map<char32_t, int64_t> sounds;

    // What is said in one go: the sounds, and the words they belong to (-1: none).
    struct Sentence {
        std::vector<int64_t> sounds;
        std::vector<int> word;
        std::vector<Text> words;
        bool matches = false;
    };

    template <typename T>
    Ort::Value tensor(std::vector<T> & v, std::vector<int64_t> shape) {
        return Ort::Value::CreateTensor<T>(memory, v.data(), v.size(), shape.data(), shape.size());
    }
    Ort::Value tensor(bool * v, size_t n, std::vector<int64_t> shape) {
        return Ort::Value::CreateTensor<bool>(memory, v, n, shape.data(), shape.size());
    }

    Sentence sentence(const std::vector<Text> & parts) {
        Sentence s;
        Text sound;
        for (const Text & part : parts) {
            if (part.size() == 1 && is_mark(part[0])) {
                while (!sound.empty() && sound.back() == ' ') {
                    sound.pop_back();
                }
                sound += part + U" ";
                if (!s.words.empty()) {
                    s.words.back() += part;
                }
                continue;
            }
            // what is in Latin letters is read as English
            std::vector<std::pair<bool, Text>> runs;
            for (const Text & w : words_in(part)) {
                s.words.push_back(w);
                size_t from = 0;
                while (from < w.size()) {
                    const bool latin = is_latin(w[from]);
                    size_t to = from + 1;
                    while (to < w.size() && (is_latin(w[to]) || (latin && w[to] == '\'')) == latin) {
                        to++;
                    }
                    if (runs.empty() || runs.back().first != latin) {
                        runs.emplace_back(latin, Text());
                    }
                    runs.back().second += (runs.back().second.empty() ? U"" : U" ") + w.substr(from, to - from);
                    from = to;
                }
            }
            for (const auto & run : runs) {
                const Text heard = run.first ? of_english(spoken(run.second, "en-us")) : of_india(spoken(run.second, language), language);
                if (!heard.empty()) {
                    sound += heard + U" ";
                }
            }
        }
        // the alphabet has no letter for these
        static const Changes NEAR = {{U"ɭ", U"l"}, {U"ʉ", U"u"}};
        for (const auto & c : NEAR) {
            replace(sound, c.first, c.second);
        }
        int word = -1, last = -1;
        bool in_word = false;
        const auto add = [&](int64_t id, int of) {
            s.sounds.push_back(id);
            s.word.push_back(of);
        };
        add(0, -1);
        for (char32_t c : sound) {
            const auto it = sounds.find(c);
            if (it == sounds.end() || (it->second == SPACE && (s.sounds.back() == SPACE || s.sounds.size() == 1))) {
                continue;
            }
            if (it->second == SPACE) {
                add(SPACE, -1);
                in_word = false;
            } else if (is_mark_sound(it->second)) {
                add(it->second, last);
            } else {
                word += in_word ? 0 : 1;
                in_word = true;
                add(it->second, word);
                last = word;
            }
        }
        if (s.sounds.back() == SPACE) {
            s.sounds.pop_back();
            s.word.pop_back();
        }
        add(0, -1);
        s.matches = word + 1 == static_cast<int>(s.words.size());
        return s;
    }

    // A text in sentences short enough to be read at once, parted at punctuation.
    std::vector<Sentence> sentences(const std::string & text) {
        const std::vector<Text> parts = at_marks(made_plain(text, language));
        Sentence whole = sentence(parts);
        if (whole.sounds.size() <= LONGEST + 2) {
            return {whole};
        }
        std::vector<Sentence> out;
        std::vector<Text> now;
        const auto finish = [&] {
            if (!now.empty()) {
                Sentence s = sentence(now);
                if (s.sounds.size() > 2) {
                    out.push_back(std::move(s));
                }
                now.clear();
            }
        };
        size_t length = 0;
        for (const Text & part : parts) {
            // no punctuation at all for so long: words, a few at a time
            std::vector<Text> some(1, part);
            if (part.size() > 1 && sentence(some).sounds.size() > LONGEST) {
                some.assign(1, Text());
                for (const Text & w : words_in(part)) {
                    if (some.back().size() > 150) {
                        some.emplace_back();
                    }
                    some.back() += w.substr(0, 150) + U" ";
                }
            }
            for (const Text & one : some) {
                const size_t n = one.size() > 1 ? sentence({one}).sounds.size() : 1;
                if (length + n > LONGEST && one.size() > 1) {
                    finish();
                    length = 0;
                }
                now.push_back(one);
                length += n;
            }
        }
        finish();
        return out;
    }

    std::vector<int64_t> pieces_of(const Sentence & s, std::vector<int> & owner) {
        std::vector<int64_t> ids = {2};
        owner = {-1};
        for (size_t w = 0; w < s.words.size() && ids.size() < 500; w++) {
            for (int64_t p : pieces->of(bare(s.words[w]))) {
                ids.push_back(p >= 0 && static_cast<size_t>(p) < renumbered.size() ? renumbered[static_cast<size_t>(p)] : 1);
                owner.push_back(static_cast<int>(w));
            }
        }
        ids.push_back(3);
        owner.push_back(-1);
        return ids;
    }

    std::vector<float> say(const Sentence & s, int speaker, float speed, std::mt19937 & dice, const std::function<bool()> & go_on) {
        const Ort::RunOptions run;
        const int64_t n = static_cast<int64_t>(s.sounds.size());
        const size_t count = s.sounds.size();

        std::vector<float> meaning(count * static_cast<size_t>(WORD), 0.0f);
        std::unique_ptr<bool[]> has(new bool[count]());
        if (s.matches) {
            std::vector<int> owner;
            std::vector<int64_t> ids = pieces_of(s, owner);
            const char * in[] = {"ids"};
            const char * out[] = {"vectors"};
            Ort::Value given = tensor(ids, {1, static_cast<int64_t>(ids.size())});
            const auto got = words.Run(run, in, &given, 1, out, 1);
            const float * v = got[0].GetTensorData<float>();
            std::vector<float> mean(s.words.size() * static_cast<size_t>(WORD), 0.0f), many(s.words.size(), 0.0f);
            for (size_t i = 0; i < owner.size(); i++) {
                if (owner[i] >= 0) {
                    many[static_cast<size_t>(owner[i])]++;
                    for (size_t k = 0; k < static_cast<size_t>(WORD); k++) {
                        mean[static_cast<size_t>(owner[i]) * static_cast<size_t>(WORD) + k] += v[i * static_cast<size_t>(WORD) + k];
                    }
                }
            }
            for (size_t i = 0; i < count; i++) {
                if (s.word[i] >= 0) {
                    const size_t w = static_cast<size_t>(s.word[i]);
                    has[i] = true;
                    for (size_t k = 0; k < static_cast<size_t>(WORD); k++) {
                        meaning[i * static_cast<size_t>(WORD) + k] = mean[w * static_cast<size_t>(WORD) + k] / std::max(many[w], 1.0f);
                    }
                }
            }
        }
        if (!go_on()) {
            return {};
        }

        std::vector<int64_t> ids = s.sounds, who = {speaker}, tongue = {language_id};
        std::vector<Ort::Value> given;
        given.push_back(tensor(ids, {1, n}));
        given.push_back(tensor(meaning, {1, n, WORD}));
        given.push_back(tensor(has.get(), count, {1, n}));
        given.push_back(tensor(who, {1}));
        given.push_back(tensor(tongue, {1}));
        const char * read_in[] = {"ids", "word_vec", "has_word", "voice", "language"};
        const char * read_out[] = {"heard", "ck", "cv"};
        auto heard = read.Run(run, read_in, given.data(), given.size(), read_out, 3);

        // the melody, a sound at a time; a breath may come after a pause
        std::vector<std::array<int64_t, CODES>> rows;
        std::vector<int64_t> said;
        std::vector<float> nothing(1);
        const std::array<int64_t, 5> none = {4, 1, 6, 0, 64};
        Ort::Value k = Ort::Value::CreateTensor<float>(memory, nothing.data(), 0, none.data(), none.size());
        Ort::Value v = Ort::Value::CreateTensor<float>(memory, nothing.data(), 0, none.data(), none.size());
        std::vector<int64_t> last(CODES, 0);
        int64_t pitch = FIRST_PITCH, energy = FIRST_ENERGY;
        const char * write_in[] = {"heard", "ck", "cv", "token", "at", "first", "last_row", "prev_pitch", "prev_energy", "may_breathe", "chance", "k", "v"};
        const char * write_out[] = {"row", "k_now", "v_now"};
        for (int64_t i = 0; i < n;) {
            if (!go_on()) {
                return {};
            }
            const bool breath = !rows.empty() && rows.back()[BREATHES] == 1 && said.back() != BREATH;
            // a breath belongs to the sound before it
            std::vector<int64_t> token = {breath ? BREATH : ids[static_cast<size_t>(i)]}, at = {breath ? i - 1 : i}, p = {pitch}, e = {energy};
            bool first = rows.empty(), may = !breath && is_pause(token[0]) && i + 1 < n;
            std::vector<float> chance(CODES);
            for (float & c : chance) {
                c = static_cast<float>(dice() >> 8) / 16777216.0f;
            }
            const auto view = [&](Ort::Value & of) {  // the same numbers, not a copy
                const auto shape = of.GetTensorTypeAndShapeInfo().GetShape();
                size_t size = 1;
                for (int64_t d : shape) {
                    size *= static_cast<size_t>(d);
                }
                return Ort::Value::CreateTensor<float>(memory, of.GetTensorMutableData<float>(), size, shape.data(), shape.size());
            };
            std::vector<Ort::Value> step;
            step.push_back(view(heard[0]));
            step.push_back(view(heard[1]));
            step.push_back(view(heard[2]));
            step.push_back(tensor(token, {}));
            step.push_back(tensor(at, {}));
            step.push_back(tensor(&first, 1, {}));
            step.push_back(tensor(last, {CODES}));
            step.push_back(tensor(p, {}));
            step.push_back(tensor(e, {}));
            step.push_back(tensor(&may, 1, {}));
            step.push_back(tensor(chance, {CODES}));
            step.push_back(std::move(k));
            step.push_back(std::move(v));
            auto got = write.Run(run, write_in, step.data(), step.size(), write_out, 3);
            std::copy_n(got[0].GetTensorData<int64_t>(), static_cast<size_t>(CODES), last.begin());
            k = std::move(got[1]);
            v = std::move(got[2]);
            rows.emplace_back();
            std::copy(last.begin(), last.end(), rows.back().begin());
            said.push_back(token[0]);
            if (last[VOICED] == 1) {
                pitch = last[PITCH + PITCHES - 1];
            }
            energy = last[ENERGY + ENERGIES - 1];
            i += breath ? 0 : 1;
        }
        rows.front()[DUR] = std::min(rows.front()[DUR], EDGE);
        rows.back()[DUR] = std::min(rows.back()[DUR], EDGE);

        // which sound it is every 25 ms, and how high and loud twice as often
        std::vector<int64_t> of;
        std::vector<float> hz, loud;
        for (size_t i = 0; i < rows.size(); i++) {
            const auto & r = rows[i];
            int64_t d = r[DUR];
            if (d > 0 && speed != 1.0f) {
                d = std::max<int64_t>(1, std::llround(static_cast<double>(d) / speed));
            }
            const size_t from = hz.size(), frames = static_cast<size_t>(2 * d);
            of.insert(of.end(), static_cast<size_t>(d), static_cast<int64_t>(i));
            hz.resize(from + frames, 0.0f);
            loud.resize(from + frames, 0.0f);
            if (d == 0) {
                continue;
            }
            float points[PITCHES];
            for (int j = 0; j < ENERGIES; j++) {
                points[j] = ENERGY_LOW + ENERGY_STEP * static_cast<float>(r[static_cast<size_t>(ENERGY + j)]);
            }
            line(points, ENERGIES, frames, loud.data() + from);
            if (r[VOICED] == 1) {
                const auto part = [&](int64_t x) {  // as much of it as before the speed was changed
                    const auto y = static_cast<size_t>(speed == 1.0f ? x : std::llround(static_cast<double>(x) / speed));
                    return std::min(y, frames);
                };
                const size_t a = part(r[UV0]), b = frames - part(r[UV1]);
                for (int j = 0; j < PITCHES; j++) {
                    points[j] = PITCH_LOW + PITCH_STEP * static_cast<float>(r[static_cast<size_t>(PITCH + j)]);
                }
                if (b > a) {
                    line(points, PITCHES, b - a, hz.data() + from + a);
                    for (size_t j = from + a; j < from + b; j++) {
                        hz[j] = 100.0f * std::exp2((hz[j] + PITCH_SHIFT) / 12.0f);
                    }
                }
            }
        }
        if (of.empty() || !go_on()) {
            return {};
        }
        const size_t length = std::min(count - 2, STYLES) - 1;
        std::vector<float> sounds_like(static_cast<size_t>(STYLE));
        std::copy_n(style.begin() + static_cast<std::ptrdiff_t>((static_cast<size_t>(speaker) * STYLES + length) * static_cast<size_t>(STYLE)),
                    static_cast<size_t>(STYLE), sounds_like.begin());
        std::vector<Ort::Value> last_step;
        last_step.push_back(tensor(said, {1, static_cast<int64_t>(said.size())}));
        last_step.push_back(tensor(of, {static_cast<int64_t>(of.size())}));
        last_step.push_back(tensor(hz, {1, static_cast<int64_t>(hz.size())}));
        last_step.push_back(tensor(loud, {1, static_cast<int64_t>(loud.size())}));
        last_step.push_back(tensor(sounds_like, {1, STYLE}));
        const char * speak_in[] = {"ids", "of", "pitch", "energy", "style"};
        const char * speak_out[] = {"sound"};
        const auto sound = speak.Run(run, speak_in, last_step.data(), last_step.size(), speak_out, 1);
        const float * wave = sound[0].GetTensorData<float>();
        std::vector<float> out(wave, wave + sound[0].GetTensorTypeAndShapeInfo().GetElementCount());
        for (float & x : out) {
            x = std::min(1.0f, std::max(-1.0f, x));
        }
        return out;
    }
};

const std::vector<std::string> & Mithi::files() {
    static const std::vector<std::string> FILES = {"decoder.safetensors", "writer.safetensors", "voices.safetensors",
                                                   "indic_encoder/model.safetensors",
                                                   "indic_encoder/old2new.npy", "indic_encoder/spiece.model"};
    return FILES;
}

bool Mithi::reads(const std::string & language) {
    return std::any_of(std::begin(LANGUAGES), std::end(LANGUAGES), [&](const char * l) { return language == l; });
}

Mithi::Mithi(const std::string & graphs, const std::string & folder, const std::string & espeak_data,
             const std::string & language, int threads) : in(new Inside) {
    in->language = language;
    while (language != LANGUAGES[in->language_id]) {
        in->language_id++;
    }
    for (const auto & s : mithi_tables::SOUNDS) {
        in->sounds.emplace(s.letter, s.id);
    }
    // once for the program: a second one frees what the first has
    static std::string data;
    std::unique_lock<std::mutex> lock(espeak_mu);
    if (data != espeak_data) {
        if (!data.empty()) {
            espeak_Terminate();
        }
        data.clear();
        if (espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, espeak_data.c_str(), espeakINITIALIZE_DONT_EXIT) < 0) {
            throw std::runtime_error("espeak-ng couldn't read its data in " + espeak_data);
        }
        data = espeak_data;
    }
    lock.unlock();
    in->style = styles(folder + "/voices.safetensors");
    in->renumbered = numbers(folder + "/indic_encoder/old2new.npy");
    in->pieces.reset(new Pieces(folder + "/indic_encoder/spiece.model"));
    const auto open = [&](const char * name) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        // the weights are in the makers' files, not beside the graph
        options.AddConfigEntry("session.model_external_initializers_file_folder_path", folder.c_str());
        std::ifstream file(path_of(graphs + "/mithi-" + name + ".onnx"), std::ios::binary);
        const std::string graph((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (graph.empty()) {
            throw std::runtime_error("no file " + graphs + "/mithi-" + name + ".onnx");
        }
        return Ort::Session(environment(), graph.data(), graph.size(), options);
    };
    in->words = open("words");
    in->read = open("read");
    in->write = open("write");
    in->speak = open("speak");
}

Mithi::~Mithi() = default;

std::vector<float> Mithi::say(const std::string & text, int speaker, float speed, const std::function<bool()> & go_on) {
    std::vector<float> out;
    // the same dice each time: a sentence sounds the same when it is said again
    std::mt19937 dice(0);
    for (const auto & s : in->sentences(text)) {
        if (s.sounds.size() <= 2) {
            continue;
        }
        const std::vector<float> part = in->say(s, speaker, speed, dice, go_on);
        if (!go_on()) {
            return {};
        }
        if (!out.empty()) {
            out.resize(out.size() + RATE * 15 / 100, 0.0f);
        }
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

void Mithi::explain(const std::string & text, std::vector<int64_t> & sounds, std::vector<int64_t> & pieces) {
    for (const auto & s : in->sentences(text)) {
        sounds.insert(sounds.end(), s.sounds.begin(), s.sounds.end());
        if (s.matches) {
            std::vector<int> owner;
            const auto ids = in->pieces_of(s, owner);
            pieces.insert(pieces.end(), ids.begin(), ids.end());
        }
    }
}
