// quickai-voice: answers read aloud for QuickAI, with a voice of sherpa-onnx (Kokoro, Kitten, Matcha or VITS; espeak-ng
// says the words a voice's lexicon lacks) or with Mithi (mithi.h), and, with --hear, what a person said written down by a speech model of
// sherpa-onnx (Omnilingual ASR, for the languages whisper writes poorly; Parakeet, for the languages of Europe).
//
// QuickAI starts it and keeps it running while answers are read: a voice is loaded once, and each sentence is a request
// on its input, made into sound one ahead of what plays and played on this computer's sound device. Its output says, in
// lines of JSON, when a sentence begins to be heard and when it has been. It opens the voice's files and the sound
// device, and no connection; no voice comes with it.
//
//   quickai-voice [--threads N] [--verbose] [--no-sound]
//   quickai-voice --hear --model <model.onnx> --tokens <tokens.txt> [--threads N] [--verbose]
//   quickai-voice --hear --encoder <e.onnx> --decoder <d.onnx> --joiner <j.onnx> --tokens <tokens.txt> [...]
//   quickai-voice --version
//
// --hear speaks quickai-whisper's protocol (README.md), and opens no sound device:
//   started:  {"ready":true,"version":"0.2.0","sherpa_onnx":"1.13.8"} or {"ready":false,"error":"..."}, and it ends
//   request:  a line `transcribe <id> <samples> <language>`, then <samples> samples of 16 kHz mono as 32-bit floats,
//             little-endian, -1 to 1 (the model tells the language itself: `language` is only said back)
//   answer:   {"id":<id>,"text":"...","language":"ml","ms":212} or {"id":<id>,"error":"..."}
//
// The protocol (README.md), a request a line on the input, an answer a line on the output:
//   started:  {"ready":true,"version":"0.2.0","sherpa_onnx":"1.13.8","sound":true}
//   load<TAB>{"kind":"kokoro","model":...,"voices":...,"tokens":...,"lexicon":"a.txt,b.txt",...}
//             -> {"loaded":true,"speakers":54,"rate":24000} or {"loaded":false,"error":"..."}
//   say<TAB><id><TAB><speaker><TAB><speed><TAB><text>
//   play<TAB><id><TAB><bytes>, then <bytes> bytes of a WAV (or MP3, FLAC) file
//             -> {"id":7,"began":true} when it begins to be heard, {"id":7,"ended":true} when it has been,
//                or {"id":7,"error":"..."}
//   stop      -> {"id":7,"ended":true,"stopped":true} for each one not yet ended, then {"stopped":true}
//   quit, or the end of the input, ends it.

#include "miniaudio.h"
#include "sherpa-onnx/c-api/c-api.h"
#ifdef QUICKAI_VOICE_MITHI
#include "mithi.h"
#else
class Mithi {};
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cctype>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#ifndef QUICKAI_VOICE_VERSION
#define QUICKAI_VOICE_VERSION "0.0.0"
#endif

namespace {

// the rate everything is played at: each sentence is made into it, and the device takes it from there
constexpr ma_uint32 RATE = 48000;
// the longest line of the input (a sentence), and the largest sound file a play may bring
constexpr size_t LONGEST_LINE = 1 << 20;
constexpr long long LARGEST_FILE = 256LL << 20;

bool verbose = false;

void note(const char * format, ...) {
    if (!verbose) {
        return;
    }
    va_list args;
    va_start(args, format);
    fputs("quickai-voice: ", stderr);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    va_end(args);
}

// `text` as a JSON string, quotes and all
std::string json(const std::string & text) {
    std::string out = "\"";
    for (unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out + "\"";
}

// ---- what is said, and what is still owed an answer -----------------------------------------------------------------

// The output is one line at a time from three threads (this one, the voice's and the player's), and every id that was
// given and has not ended or failed is owed exactly one end: what is owed and the lines are kept under one lock, so that
// a stop that has answered an id can never be followed by another answer to it.
std::mutex out_mu;
std::set<long long> owed;

void write_line(const std::string & line) {
    fputs(line.c_str(), stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

void say(const std::string & line) {
    std::lock_guard<std::mutex> lock(out_mu);
    write_line(line);
}

std::string id_json(long long id) {
    return "{\"id\":" + std::to_string(id);
}

void owe(long long id) {
    std::lock_guard<std::mutex> lock(out_mu);
    owed.insert(id);
}

void began(long long id) {
    std::lock_guard<std::mutex> lock(out_mu);
    if (owed.count(id)) {
        write_line(id_json(id) + ",\"began\":true}");
    }
}

void ended(long long id) {
    std::lock_guard<std::mutex> lock(out_mu);
    if (owed.erase(id)) {
        write_line(id_json(id) + ",\"ended\":true}");
    }
}

void failed(long long id, const std::string & why) {
    std::lock_guard<std::mutex> lock(out_mu);
    if (owed.erase(id)) {
        write_line(id_json(id) + ",\"error\":" + json(why) + "}");
    }
}

// Every id still owed ends, stopped (a stop or a load), and with `then` a line after them.
void end_all_owed(const char * then) {
    std::lock_guard<std::mutex> lock(out_mu);
    for (long long id : owed) {
        write_line(id_json(id) + ",\"ended\":true,\"stopped\":true}");
    }
    owed.clear();
    if (then) {
        write_line(then);
    }
}

// ---- the voice ------------------------------------------------------------------------------------------------------

struct Voice {
    // one of the two
    const SherpaOnnxOfflineTts * tts = nullptr;
    std::unique_ptr<Mithi> mithi;
    int speakers = 0;
    int rate = 0;
};

// held while the voice makes a sentence, and while it is replaced
std::mutex voice_mu;
Voice voice;
// a voice is loaded: read by the input without the lock, which the voice holds while it makes a sentence
std::atomic<bool> has_voice{false};
int threads = 1;

// A stop or a load ends everything given before it: what is made or played for an earlier epoch is thrown away.
std::atomic<unsigned> epoch{0};

// The flat JSON object of a load: string values only, with \" \\ \/ \b \f \n \r \t \uXXXX escapes.
bool parse_object(const std::string & text, std::map<std::string, std::string> & out, std::string & error) {
    size_t i = 0;
    auto space = [&] {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) {
            ++i;
        }
    };
    auto put_utf8 = [](std::string & s, unsigned cp) {
        if (cp < 0x80) {
            s += static_cast<char>(cp);
        } else if (cp < 0x800) {
            s += static_cast<char>(0xC0 | (cp >> 6));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            s += static_cast<char>(0xE0 | (cp >> 12));
            s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            s += static_cast<char>(0xF0 | (cp >> 18));
            s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        }
    };
    auto hex4 = [&](unsigned & v) {
        if (i + 4 > text.size()) {
            return false;
        }
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = text[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= c - '0';
            } else if (c >= 'a' && c <= 'f') {
                v |= c - 'a' + 10;
            } else if (c >= 'A' && c <= 'F') {
                v |= c - 'A' + 10;
            } else {
                return false;
            }
        }
        return true;
    };
    auto string = [&](std::string & s) {
        if (i >= text.size() || text[i] != '"') {
            return false;
        }
        ++i;
        while (i < text.size() && text[i] != '"') {
            char c = text[i++];
            if (c != '\\') {
                s += c;
                continue;
            }
            if (i >= text.size()) {
                return false;
            }
            char e = text[i++];
            switch (e) {
                case '"': s += '"'; break;
                case '\\': s += '\\'; break;
                case '/': s += '/'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case 'u': {
                    unsigned cp = 0;
                    if (!hex4(cp)) {
                        return false;
                    }
                    // a surrogate pair is one character
                    if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < text.size() && text[i] == '\\' && text[i + 1] == 'u') {
                        i += 2;
                        unsigned low = 0;
                        if (!hex4(low) || low < 0xDC00 || low > 0xDFFF) {
                            return false;
                        }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    }
                    put_utf8(s, cp);
                    break;
                }
                default: return false;
            }
        }
        if (i >= text.size()) {
            return false;
        }
        ++i;
        return true;
    };
    space();
    if (i >= text.size() || text[i] != '{') {
        error = "a load is an object";
        return false;
    }
    ++i;
    space();
    if (i < text.size() && text[i] == '}') {
        return true;
    }
    while (true) {
        std::string key, value;
        space();
        if (!string(key)) {
            error = "a key of the load is not a string";
            return false;
        }
        space();
        if (i >= text.size() || text[i] != ':') {
            error = "no : after " + key;
            return false;
        }
        ++i;
        space();
        if (!string(value)) {
            error = "the value of " + key + " is not a string";
            return false;
        }
        out[key] = value;
        space();
        if (i < text.size() && text[i] == ',') {
            ++i;
            continue;
        }
        if (i < text.size() && text[i] == '}') {
            return true;
        }
        error = "the load is not a whole object";
        return false;
    }
}

bool file_exists(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    fclose(f);
    return true;
}

// the whole of a file, or false
bool read_file(const std::string & path, std::vector<unsigned char> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    out.clear();
    unsigned char part[1 << 16];
    size_t got;
    while ((got = fread(part, 1, sizeof part, f)) > 0) {
        out.insert(out.end(), part, part + got);
    }
    fclose(f);
    return true;
}

// Where the instructions of `index` (phonindex) begin: true for each of its 16-bit words that is one. Empty when it
// does not read as instructions from its start to its end, or a jump or a call goes elsewhere than to one. phonindex is
// a small program for each phoneme, which espeak-ng (InterpretPhoneme in its synthdata.c) runs without a look at where
// the file ends: one of the right length that is blank or damaged would crash it.
std::vector<bool> instructions_of(const std::vector<unsigned char> & index) {
    const size_t words = index.size() / 2;
    const auto word = [&](size_t i) { return static_cast<unsigned>(index[2 * i] | (index[2 * i + 1] << 8)); };
    std::vector<bool> begins(words, false);
    std::vector<size_t> targets;
    // the first word is none: a phoneme whose program is 0 has no program
    size_t at = 1;
    while (at < words) {
        const unsigned instruction = word(at), kind = (instruction >> 8) & 0xF, data = instruction & 0xFF;
        size_t length = 1;
        bool known = true;
        switch (instruction >> 12) {
            case 0:
                if (kind == 0) {
                    known = data >= 1 && data <= 3;  // return, continue, not
                } else if (kind == 0xD) {
                    length = 1 + std::min(8u, (data + 1) / 2);  // the name in IPA, two bytes a word, 16 at most
                } else {
                    known = kind < 0xD;
                }
                break;
            case 1:  // change the phoneme, by its stress
                known = kind < 8;
                break;
            case 2:
            case 3:  // a condition
                length = kind == 6 || kind == 0xD ? 2 : 1;
                break;
            case 6:
                if (kind >> 1 == 0 || kind >> 1 == 4) {  // jump, always or where the condition is false
                    targets.push_back(at + data);
                } else {
                    // by the type of the next vowel or the last one: six choices of two words each
                    known = kind >> 1 == 5 || kind >> 1 == 6;
                    length = 13;
                }
                break;
            case 9:  // call, and the envelopes of pitch and loudness
                known = kind >= 1 && kind <= 3;
                length = 2;
                if (kind == 1 && at + 1 < words) {
                    targets.push_back((static_cast<size_t>(instruction & 0xF) << 16) | word(at + 1));
                }
                break;
            case 0xA:  // how a vowel begins and ends
                known = kind == 1 || kind == 2;
                length = 4;
                break;
            case 0xB:
            case 0xC:
            case 0xD:
            case 0xE:
            case 0xF:  // sounds
                length = 2;
                break;
            default:
                known = false;
        }
        if (!known || length > words - at) {
            return {};
        }
        begins[at] = true;
        at += length;
    }
    for (size_t target : targets) {
        if (target >= words || !begins[target]) {
            return {};
        }
    }
    return begins;
}

// Whether `tab` (phontab) and `index` (phonindex) hold together: a count of tables, then for each its count of phonemes,
// the table it builds on (1 is the first, 0 none), two bytes, its name, and 16 bytes a phoneme, with where in phonindex
// its program begins at the ninth (0: none). espeak-ng follows all of these without a look at how long the files are,
// and crashes, or says other words, where one is cut short or damaged.
bool phoneme_tables_whole(const std::vector<unsigned char> & tab, const std::vector<unsigned char> & index) {
    constexpr size_t MOST_TABLES = 150, NAME = 32, PHONEME = 16;
    const std::vector<bool> begins = instructions_of(index);
    if (begins.empty() || tab.size() < 4 || tab[0] == 0 || tab[0] > MOST_TABLES) {
        return false;
    }
    size_t at = 4;
    for (size_t table = 0; table < tab[0]; ++table) {
        if (tab.size() - at < 4 + NAME) {
            return false;
        }
        const size_t phonemes = tab[at];
        // a table builds on one before it, never on itself
        if (tab[at + 1] > table || !memchr(&tab[at + 4], '\0', NAME)) {
            return false;
        }
        at += 4 + NAME;
        if (tab.size() - at < phonemes * PHONEME) {
            return false;
        }
        for (size_t k = 0; k < phonemes; ++k, at += PHONEME) {
            const size_t program = tab[at + 8] | (tab[at + 9] << 8);
            if (program != 0 && (program >= begins.size() || !begins[program])) {
                return false;
            }
        }
    }
    return at == tab.size();
}

// What is wrong with espeak-ng's data in `dir`, or "" when espeak-ng can start with it: the four files it reads then,
// what phondata begins with (the data's version and its rate, little-endian; those of the espeak-ng in sherpa-onnx
// 1.13.8), and the phoneme tables. espeak-ng ends the whole program over the first two (library_exit), so they are
// checked first. The rest of phondata, and intonations, are for espeak-ng's own voice, which is never heard here.
std::string wrong_with_espeak_data(const std::string & dir) {
    static const unsigned char begins[8] = {0x01, 0x48, 0x01, 0x00, 0x22, 0x56, 0x00, 0x00};
    std::map<std::string, std::vector<unsigned char>> files;
    for (const char * name : {"phontab", "phonindex", "phondata", "intonations"}) {
        const std::string path = dir + "/" + name;
        if (!read_file(path, files[name])) {
            return "no file " + path + " (data_dir)";
        }
        if (files[name].empty()) {
            return "nothing in " + path + " (data_dir)";
        }
    }
    const std::vector<unsigned char> & phondata = files["phondata"];
    if (phondata.size() < sizeof begins || memcmp(phondata.data(), begins, sizeof begins) != 0) {
        return "damaged, or of another espeak-ng: " + dir + "/phondata (data_dir)";
    }
    if (!phoneme_tables_whole(files["phontab"], files["phonindex"])) {
        return "damaged: " + dir + "/phontab or phonindex (data_dir)";
    }
    return "";
}

// What `make` makes with sherpa-onnx, or nullptr: onnxruntime's exceptions (a model that is cut short, or none) come
// through sherpa-onnx's C API, and would end the program.
template <typename Make>
auto made_or_null(Make make) -> decltype(make()) {
    try {
        return make();
    } catch (const std::exception & e) {
        note("%s", e.what());
    } catch (...) {
        note("sherpa-onnx threw what is no std::exception");
    }
    return nullptr;
}

// Put in the place of the voice there was, which is freed.
void put(Voice made) {
    std::lock_guard<std::mutex> lock(voice_mu);
    if (voice.tts) {
        SherpaOnnxDestroyOfflineTts(voice.tts);
    }
    voice = std::move(made);
    has_voice = true;
}

#ifdef QUICKAI_VOICE_MITHI
// Mithi: the makers' files in "dir", the graphs that came with this program in "graphs", and "language".
std::string load_mithi(const std::map<std::string, std::string> & given, int & speakers, int & rate) {
    for (const char * key : {"graphs", "dir", "data_dir", "language"}) {
        auto it = given.find(key);
        if (it == given.end() || it->second.empty()) {
            return std::string("a mithi voice needs ") + key;
        }
    }
    const std::string & dir = given.at("dir");
    if (!Mithi::reads(given.at("language"))) {
        return "Mithi doesn't read the language " + given.at("language");
    }
    for (const std::string & file : Mithi::files()) {
        if (!file_exists(dir + "/" + file)) {
            return "no file " + dir + "/" + file + " (dir)";
        }
    }
    const std::string wrong = wrong_with_espeak_data(given.at("data_dir"));
    if (!wrong.empty()) {
        return wrong;
    }
    const auto started = std::chrono::steady_clock::now();
    Voice made;
    try {
        made.mithi.reset(new Mithi(given.at("graphs"), dir, given.at("data_dir"), given.at("language"), threads));
    } catch (const std::exception & e) {
        note("%s", e.what());
        return std::string("the voice could not be loaded: ") + e.what();
    }
    speakers = made.speakers = Mithi::SPEAKERS;
    rate = made.rate = Mithi::RATE;
    put(std::move(made));
    note("mithi voice loaded in %.2f s", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    return "";
}
#endif

// The voice a load describes, made and put in place of the one there was. The files are checked first, so that what
// is missing is said by its name (sherpa-onnx says it only on its error output).
std::string load_voice(const std::map<std::string, std::string> & given, int & speakers, int & rate) {
    auto get = [&](const char * key) -> const std::string & {
        static const std::string none;
        auto it = given.find(key);
        return it == given.end() ? none : it->second;
    };
    const std::string kind = get("kind");
    std::vector<const char *> needed;
#ifdef QUICKAI_VOICE_MITHI
    if (kind == "mithi") {
        return load_mithi(given, speakers, rate);
    }
#endif
    if (kind == "kokoro") {
        needed = {"model", "voices", "tokens"};
    } else if (kind == "kitten") {
        needed = {"model", "voices", "tokens"};
    } else if (kind == "vits") {
        needed = {"model", "tokens"};
    } else if (kind == "matcha") {
        needed = {"acoustic_model", "vocoder", "tokens"};
    } else {
        return "no kind of voice " + kind + " (kokoro, kitten, matcha, mithi or vits)";
    }
    for (const char * key : needed) {
        if (get(key).empty()) {
            return std::string("a ") + kind + " voice needs " + key;
        }
        if (!file_exists(get(key))) {
            return std::string("no file ") + get(key) + " (" + key + ")";
        }
    }
    // a lexicon may be several files, separated by commas: each one is there
    std::string lexicon = get("lexicon");
    size_t start = 0;
    while (start < lexicon.size()) {
        size_t comma = lexicon.find(',', start);
        std::string file = lexicon.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!file.empty() && !file_exists(file)) {
            return "no file " + file + " (lexicon)";
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    if (!get("data_dir").empty()) {
        const std::string wrong = wrong_with_espeak_data(get("data_dir"));
        if (!wrong.empty()) {
            return wrong;
        }
    }

    SherpaOnnxOfflineTtsConfig config;
    memset(&config, 0, sizeof config);
    config.model.num_threads = threads;
    config.model.debug = verbose ? 1 : 0;
    config.model.provider = "cpu";
    // QuickAI gives a sentence at a time
    config.max_num_sentences = 1;
    config.rule_fsts = get("rule_fsts").c_str();
    config.rule_fars = get("rule_fars").c_str();
    if (kind == "kokoro") {
        config.model.kokoro.model = get("model").c_str();
        config.model.kokoro.voices = get("voices").c_str();
        config.model.kokoro.tokens = get("tokens").c_str();
        config.model.kokoro.data_dir = get("data_dir").c_str();
        config.model.kokoro.dict_dir = get("dict_dir").c_str();
        config.model.kokoro.lexicon = get("lexicon").c_str();
        config.model.kokoro.lang = get("lang").c_str();
        config.model.kokoro.length_scale = 1.0f;
    } else if (kind == "kitten") {
        config.model.kitten.model = get("model").c_str();
        config.model.kitten.voices = get("voices").c_str();
        config.model.kitten.tokens = get("tokens").c_str();
        config.model.kitten.data_dir = get("data_dir").c_str();
        config.model.kitten.length_scale = 1.0f;
    } else if (kind == "vits") {
        config.model.vits.model = get("model").c_str();
        config.model.vits.tokens = get("tokens").c_str();
        config.model.vits.lexicon = get("lexicon").c_str();
        config.model.vits.data_dir = get("data_dir").c_str();
        config.model.vits.dict_dir = get("dict_dir").c_str();
        config.model.vits.noise_scale = 0.667f;
        config.model.vits.noise_scale_w = 0.8f;
        config.model.vits.length_scale = 1.0f;
    } else {
        config.model.matcha.acoustic_model = get("acoustic_model").c_str();
        config.model.matcha.vocoder = get("vocoder").c_str();
        config.model.matcha.tokens = get("tokens").c_str();
        config.model.matcha.lexicon = get("lexicon").c_str();
        config.model.matcha.data_dir = get("data_dir").c_str();
        config.model.matcha.dict_dir = get("dict_dir").c_str();
        config.model.matcha.noise_scale = 0.667f;
        config.model.matcha.length_scale = 1.0f;
    }
    const auto started = std::chrono::steady_clock::now();
    const SherpaOnnxOfflineTts * made = made_or_null([&] { return SherpaOnnxCreateOfflineTts(&config); });
    if (!made) {
        return "the voice could not be loaded (--verbose says why)";
    }
    Voice now;
    now.tts = made;
    speakers = now.speakers = SherpaOnnxOfflineTtsNumSpeakers(made);
    rate = now.rate = SherpaOnnxOfflineTtsSampleRate(made);
    put(std::move(now));
    note("%s voice loaded in %.2f s: %d speakers at %d Hz", kind.c_str(),
         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), speakers, rate);
    return "";
}

// `samples` at `rate`, made into RATE
std::vector<float> resampled(const float * samples, size_t n, ma_uint32 rate) {
    if (rate == RATE || n == 0) {
        return std::vector<float>(samples, samples + n);
    }
    ma_resampler_config config = ma_resampler_config_init(ma_format_f32, 1, rate, RATE, ma_resample_algorithm_linear);
    ma_resampler resampler;
    if (ma_resampler_init(&config, nullptr, &resampler) != MA_SUCCESS) {
        return {};
    }
    ma_uint64 expected = 0;
    ma_resampler_get_expected_output_frame_count(&resampler, n, &expected);
    std::vector<float> out(static_cast<size_t>(expected) + 64);
    ma_uint64 in_frames = n;
    ma_uint64 out_frames = out.size();
    ma_resampler_process_pcm_frames(&resampler, samples, &in_frames, out.data(), &out_frames);
    out.resize(static_cast<size_t>(out_frames));
    ma_resampler_uninit(&resampler, nullptr);
    return out;
}

// A sound file (WAV, MP3 or FLAC, as miniaudio reads them) as mono samples at RATE.
bool decoded(const std::vector<unsigned char> & bytes, std::vector<float> & out, std::string & error) {
    ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 1, RATE);
    ma_decoder decoder;
    if (ma_decoder_init_memory(bytes.data(), bytes.size(), &config, &decoder) != MA_SUCCESS) {
        error = "not a sound file this program reads (WAV, MP3 or FLAC)";
        return false;
    }
    float chunk[4096];
    while (true) {
        ma_uint64 got = 0;
        ma_result result = ma_decoder_read_pcm_frames(&decoder, chunk, 4096, &got);
        out.insert(out.end(), chunk, chunk + got);
        if (result != MA_SUCCESS || got == 0) {
            break;
        }
    }
    ma_decoder_uninit(&decoder);
    return true;
}

// ---- the player -----------------------------------------------------------------------------------------------------

// A sentence made into sound, at RATE, mono.
struct Clip {
    long long id = 0;
    unsigned epoch = 0;
    std::vector<float> frames;
};

// The device takes frames from a ring the player thread fills, a clip after another; what has been taken says what is
// being heard: a clip began once its first frame was taken, and ended once its last was. The device's own thread
// touches only the ring and the count, never a lock.
struct Player {
    bool sound = false;
    ma_context context;
    ma_device device;
    ma_pcm_rb ring;
    std::atomic<uint64_t> taken{0};
    std::atomic<bool> flush{false};

    std::mutex mu;
    std::condition_variable changed;
    std::deque<Clip> waiting;       // made, not yet in the ring
    struct Placed {
        long long id;
        uint64_t start, end;
        bool began;
    };
    std::deque<Placed> placed;      // in the ring, wholly or in part
    Clip writing;                   // the clip going into the ring, and how much of it is in
    size_t written_of_clip = 0;
    bool has_writing = false;
    uint64_t written = 0;           // every frame put in the ring
    bool stop_asked = false;
    bool quitting = false;

    // clips given that have not begun to be heard: the voice makes the next sentence only when there is none
    size_t not_begun() const {
        size_t n = waiting.size();
        for (const Placed & p : placed) {
            if (!p.began) {
                ++n;
            }
        }
        return n;
    }
};

Player player;

// What the device plays, for QuickAI to take out of its microphone (echo cancellation, `monitor on`): the device's thread
// copies each buffer it plays into a ring of its own (no lock), and a thread of its own writes it out as
// `{"played":"<base64>"}` lines, at 16 kHz in 16-bit samples, every 20 ms while there is sound (and for a second after).
struct Monitor {
    std::atomic<bool> on{false};
    ma_pcm_rb ring;
    bool has_ring = false;
    std::atomic<bool> quitting{false};
};

Monitor monitor;

void on_device(ma_device * device, void * output, const void *, ma_uint32 frames) {
    Player * p = static_cast<Player *>(device->pUserData);
    float * out = static_cast<float *>(output);
    if (p->flush.load()) {
        ma_uint32 left = ma_pcm_rb_available_read(&p->ring);
        while (left > 0) {
            ma_uint32 n = left;
            void * buffer = nullptr;
            if (ma_pcm_rb_acquire_read(&p->ring, &n, &buffer) != MA_SUCCESS || n == 0) {
                break;
            }
            ma_pcm_rb_commit_read(&p->ring, n);
            p->taken += n;
            left -= n;
        }
        p->flush = false;
    }
    ma_uint32 done = 0;
    while (done < frames) {
        ma_uint32 n = frames - done;
        void * buffer = nullptr;
        if (ma_pcm_rb_acquire_read(&p->ring, &n, &buffer) != MA_SUCCESS || n == 0) {
            break;
        }
        memcpy(out + done, buffer, n * sizeof(float));
        ma_pcm_rb_commit_read(&p->ring, n);
        done += n;
    }
    if (done < frames) {
        memset(out + done, 0, (frames - done) * sizeof(float));
    }
    p->taken += done;
    if (monitor.on.load(std::memory_order_acquire) && monitor.has_ring) {
        ma_uint32 left = frames;
        const float * from = out;
        while (left > 0) {
            ma_uint32 n = left;
            void * buffer = nullptr;
            // a full ring (the writer is late) loses what does not fit
            if (ma_pcm_rb_acquire_write(&monitor.ring, &n, &buffer) != MA_SUCCESS || n == 0) {
                break;
            }
            memcpy(buffer, from, n * sizeof(float));
            ma_pcm_rb_commit_write(&monitor.ring, n);
            from += n;
            left -= n;
        }
    }
}

std::string base64(const std::vector<unsigned char> & bytes) {
    static const char * digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        const unsigned v = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
        out += digits[(v >> 18) & 63];
        out += digits[(v >> 12) & 63];
        out += digits[(v >> 6) & 63];
        out += digits[v & 63];
    }
    if (i < bytes.size()) {
        const unsigned v = (bytes[i] << 16) | (i + 1 < bytes.size() ? bytes[i + 1] << 8 : 0);
        out += digits[(v >> 18) & 63];
        out += digits[(v >> 12) & 63];
        out += i + 1 < bytes.size() ? digits[(v >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

// The monitor's thread: what the device played, every 20 ms, made 16 kHz (the mean of each three samples) and written
// out while there is sound; silence longer than a second is not written (QuickAI takes what is not written as silence).
void monitor_loop() {
    std::vector<float> got;
    std::vector<unsigned char> bytes;
    int quiet_ms = 1000000;
    float carry[2];
    int carried = 0;
    while (!monitor.quitting.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        got.clear();
        ma_uint32 left = ma_pcm_rb_available_read(&monitor.ring);
        while (left > 0) {
            ma_uint32 n = left;
            void * buffer = nullptr;
            if (ma_pcm_rb_acquire_read(&monitor.ring, &n, &buffer) != MA_SUCCESS || n == 0) {
                break;
            }
            const float * f = static_cast<const float *>(buffer);
            got.insert(got.end(), f, f + n);
            ma_pcm_rb_commit_read(&monitor.ring, n);
            left -= n;
        }
        if (!monitor.on.load()) {
            carried = 0;
            quiet_ms = 1000000;
            continue;
        }
        if (got.empty()) {
            continue;
        }
        bool sound = false;
        for (float x : got) {
            if (x > 1e-4f || x < -1e-4f) {
                sound = true;
                break;
            }
        }
        quiet_ms = sound ? 0 : quiet_ms + static_cast<int>(got.size() * 1000 / RATE);
        // the samples left over from the last time (not a whole three) come first
        std::vector<float> all(carry, carry + carried);
        all.insert(all.end(), got.begin(), got.end());
        const size_t whole = all.size() / 3 * 3;
        carried = static_cast<int>(all.size() - whole);
        for (int k = 0; k < carried; ++k) {
            carry[k] = all[whole + k];
        }
        if (quiet_ms > 1000) {
            continue;
        }
        bytes.clear();
        for (size_t i = 0; i < whole; i += 3) {
            const float m = (all[i] + all[i + 1] + all[i + 2]) / 3.0f;
            const int v = static_cast<int>(std::lround(std::max(-1.0f, std::min(1.0f, m)) * 32767.0f));
            bytes.push_back(static_cast<unsigned char>(v & 0xff));
            bytes.push_back(static_cast<unsigned char>((v >> 8) & 0xff));
        }
        if (!bytes.empty()) {
            say("{\"played\":\"" + base64(bytes) + "\"}");
        }
    }
}

bool start_sound(bool silent, std::string & error) {
    ma_backend null_backend[] = {ma_backend_null};
    if (ma_context_init(silent ? null_backend : nullptr, silent ? 1 : 0, nullptr, &player.context) != MA_SUCCESS) {
        error = "no sound system";
        return false;
    }
    if (ma_pcm_rb_init(ma_format_f32, 1, RATE, nullptr, nullptr, &player.ring) != MA_SUCCESS) {
        ma_context_uninit(&player.context);
        error = "no memory for the sound";
        return false;
    }
    ma_device_config config = ma_device_config_init(ma_device_type_playback);
    config.playback.format = ma_format_f32;
    config.playback.channels = 1;
    config.sampleRate = RATE;
    config.dataCallback = on_device;
    config.pUserData = &player;
    if (ma_device_init(&player.context, &config, &player.device) != MA_SUCCESS) {
        ma_pcm_rb_uninit(&player.ring);
        ma_context_uninit(&player.context);
        error = "no sound device";
        return false;
    }
    if (ma_device_start(&player.device) != MA_SUCCESS) {
        ma_device_uninit(&player.device);
        ma_pcm_rb_uninit(&player.ring);
        ma_context_uninit(&player.context);
        error = "the sound device could not be started";
        return false;
    }
    note("sound: %s, %s", ma_get_backend_name(player.context.backend), player.device.playback.name);
    return true;
}

// The player's thread: clips into the ring as there is room, and began and ended as the device takes them.
void play_loop() {
    std::unique_lock<std::mutex> lock(player.mu);
    while (!player.quitting) {
        if (player.stop_asked) {
            player.waiting.clear();
            player.placed.clear();
            player.has_writing = false;
            player.writing.frames.clear();
            player.written_of_clip = 0;
            // what is in the ring is dropped by the device's thread; until it has, nothing new goes in (it would be
            // dropped too)
            player.flush = true;
            for (int k = 0; k < 200 && player.flush.load(); ++k) {
                lock.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                lock.lock();
            }
            player.stop_asked = false;
            player.changed.notify_all();
            continue;
        }
        // the next clip, unless it was given before a stop or a load
        while (!player.has_writing && !player.waiting.empty()) {
            Clip clip = std::move(player.waiting.front());
            player.waiting.pop_front();
            if (clip.epoch != epoch.load()) {
                continue;
            }
            uint64_t length = clip.frames.size();
            player.placed.push_back({clip.id, player.written, player.written + length, false});
            player.writing = std::move(clip);
            player.written_of_clip = 0;
            player.has_writing = true;
        }
        if (player.has_writing) {
            while (player.written_of_clip < player.writing.frames.size()) {
                ma_uint32 n = static_cast<ma_uint32>(
                    std::min<size_t>(player.writing.frames.size() - player.written_of_clip, RATE));
                void * buffer = nullptr;
                if (ma_pcm_rb_acquire_write(&player.ring, &n, &buffer) != MA_SUCCESS || n == 0) {
                    break;
                }
                memcpy(buffer, player.writing.frames.data() + player.written_of_clip, n * sizeof(float));
                ma_pcm_rb_commit_write(&player.ring, n);
                player.written_of_clip += n;
                player.written += n;
            }
            if (player.written_of_clip >= player.writing.frames.size()) {
                player.has_writing = false;
                player.writing.frames.clear();
                player.writing.frames.shrink_to_fit();
            }
        }
        // what the device has taken: began, ended
        const uint64_t taken = player.taken.load();
        bool any = false;
        while (!player.placed.empty()) {
            Player::Placed & p = player.placed.front();
            if (!p.began && (taken > p.start || (p.start == p.end && taken >= p.start))) {
                p.began = true;
                began(p.id);
                any = true;
            }
            if (p.began && taken >= p.end && !(player.has_writing && &p == &player.placed.back())) {
                ended(p.id);
                player.placed.pop_front();
                any = true;
                continue;
            }
            break;
        }
        if (any) {
            player.changed.notify_all();
        }
        player.changed.wait_for(lock, std::chrono::milliseconds(5));
    }
}

void give_clip(Clip clip) {
    std::lock_guard<std::mutex> lock(player.mu);
    player.waiting.push_back(std::move(clip));
    player.changed.notify_all();
}

// Ends what plays and what waits to; returns once the player has dropped it all.
void stop_playing() {
    if (!player.sound) {
        return;
    }
    std::unique_lock<std::mutex> lock(player.mu);
    player.stop_asked = true;
    player.changed.notify_all();
    player.changed.wait(lock, [] { return !player.stop_asked || player.quitting; });
}

// ---- the voice's thread ---------------------------------------------------------------------------------------------

struct Job {
    long long id = 0;
    unsigned epoch = 0;
    bool sound_file = false;
    int speaker = 0;
    float speed = 1.0f;
    std::string text;
    std::vector<unsigned char> bytes;
};

std::mutex jobs_mu;
std::condition_variable jobs_changed;
std::deque<Job> jobs;
bool jobs_closed = false;

int32_t keep_making(const float *, int32_t, float, void * arg) {
    return *static_cast<unsigned *>(arg) == epoch.load() ? 1 : 0;
}

void make_loop() {
    while (true) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(jobs_mu);
            jobs_changed.wait(lock, [] { return jobs_closed || !jobs.empty(); });
            if (jobs_closed) {
                return;
            }
            job = std::move(jobs.front());
            jobs.pop_front();
        }
        if (job.epoch != epoch.load()) {
            continue;
        }
        // one ahead: the next sentence is made while the last plays, and not before it began
        {
            std::unique_lock<std::mutex> lock(player.mu);
            player.changed.wait(lock, [&] {
                return player.quitting || job.epoch != epoch.load() || player.not_begun() == 0;
            });
            if (player.quitting) {
                return;
            }
        }
        if (job.epoch != epoch.load()) {
            continue;
        }
        Clip clip;
        clip.id = job.id;
        clip.epoch = job.epoch;
        std::string error;
        if (job.sound_file) {
            decoded(job.bytes, clip.frames, error);
        } else if (!job.text.empty()) {
            std::lock_guard<std::mutex> lock(voice_mu);
            if (!voice.tts && !voice.mithi) {
                error = "no voice is loaded";
            } else if (voice.speakers > 0 && (job.speaker < 0 || job.speaker >= voice.speakers)) {
                error = "the voice has no speaker " + std::to_string(job.speaker) + " (0 to " +
                        std::to_string(voice.speakers - 1) + ")";
#ifdef QUICKAI_VOICE_MITHI
            } else if (voice.mithi) {
                const auto started = std::chrono::steady_clock::now();
                try {
                    const unsigned asked = job.epoch;
                    const std::vector<float> made = voice.mithi->say(job.text, job.speaker, job.speed, [asked] { return asked == epoch.load(); });
                    note("sentence %lld: %.2f s of sound in %.2f s", job.id, static_cast<double>(made.size()) / voice.rate,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
                    clip.frames = resampled(made.data(), made.size(), static_cast<ma_uint32>(voice.rate));
                } catch (const std::exception & e) {
                    note("%s", e.what());
                    error = "the sentence could not be made into sound";
                }
#endif
            } else {
                SherpaOnnxGenerationConfig config;
                memset(&config, 0, sizeof config);
                config.sid = job.speaker;
                config.speed = job.speed;
                config.silence_scale = 0.2f;
                unsigned asked = job.epoch;
                const auto started = std::chrono::steady_clock::now();
                const SherpaOnnxGeneratedAudio * audio =
                    SherpaOnnxOfflineTtsGenerateWithConfig(voice.tts, job.text.c_str(), &config, keep_making, &asked);
                if (!audio) {
                    error = "the sentence could not be made into sound";
                } else {
                    double seconds = audio->sample_rate > 0 ? static_cast<double>(audio->n) / audio->sample_rate : 0;
                    note("sentence %lld: %.2f s of sound in %.2f s", job.id, seconds,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
                    clip.frames = resampled(audio->samples, static_cast<size_t>(std::max(0, audio->n)),
                                            static_cast<ma_uint32>(audio->sample_rate));
                    SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
                }
            }
        }
        if (job.epoch != epoch.load()) {
            continue;
        }
        if (!error.empty()) {
            failed(job.id, error);
            continue;
        }
        give_clip(std::move(clip));
    }
}

void give_job(Job job) {
    std::lock_guard<std::mutex> lock(jobs_mu);
    jobs.push_back(std::move(job));
    jobs_changed.notify_all();
}

// A stop (and a load): nothing given before it is made or heard any more, and each id still owed ends.
void stop_all(const char * then) {
    epoch++;
    {
        std::lock_guard<std::mutex> lock(jobs_mu);
        jobs.clear();
    }
    stop_playing();
    end_all_owed(then);
    std::lock_guard<std::mutex> lock(player.mu);
    player.changed.notify_all();
}

// ---- the input ------------------------------------------------------------------------------------------------------

// a line of the input, without its end; false at the end of the input. A line too long is read to its end and said.
bool read_line(std::string & line, bool & too_long) {
    line.clear();
    too_long = false;
    int c;
    bool any = false;
    while ((c = getc(stdin)) != EOF) {
        any = true;
        if (c == '\n') {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            return true;
        }
        if (line.size() < LONGEST_LINE) {
            line += static_cast<char>(c);
        } else {
            too_long = true;
        }
    }
    return any;
}

// `line` cut at the first `n` tabs: n + 1 parts, the last one the rest (with any tabs it has)
std::vector<std::string> fields(const std::string & line, size_t n) {
    std::vector<std::string> out;
    size_t start = 0;
    while (out.size() < n) {
        size_t tab = line.find('\t', start);
        if (tab == std::string::npos) {
            break;
        }
        out.push_back(line.substr(start, tab - start));
        start = tab + 1;
    }
    out.push_back(line.substr(start));
    return out;
}

bool integer(const std::string & text, long long & value) {
    if (text.empty()) {
        return false;
    }
    char * end = nullptr;
    value = strtoll(text.c_str(), &end, 10);
    return end && *end == '\0';
}

int usage(int code) {
    fputs("quickai-voice " QUICKAI_VOICE_VERSION ": answers read aloud for QuickAI, with a voice of sherpa-onnx, and\n"
          "what a person said written down (--hear), and a wake word listened for (--wake).\n"
          "\n"
          "  quickai-voice [--threads N] [--verbose] [--no-sound]\n"
          "  quickai-voice --hear --model <model.onnx> --tokens <tokens.txt> [--threads N] [--verbose]\n"
          "  quickai-voice --hear --encoder <e.onnx> --decoder <d.onnx> --joiner <j.onnx> --tokens <tokens.txt>\n"
          "                [--threads N] [--verbose]\n"
          "  quickai-voice --wake --encoder <e.onnx> --decoder <d.onnx> --joiner <j.onnx> --tokens <tokens.txt>\n"
          "                [--threads N] [--verbose]\n"
          "  quickai-voice --version\n"
          "\n"
          "It reads requests on its input and answers with lines of JSON (README.md).\n",
          code == 0 ? stdout : stderr);
    return code;
}

// ---- hearing (--hear) -----------------------------------------------------------------------------------------------

// the rate recordings come at, the shortest that can be words (a click of the button), and the most a request may
// bring (ten minutes)
constexpr int HEARD_RATE = 16000;
constexpr long SHORTEST = HEARD_RATE / 4;
constexpr long MOST_SAMPLES = HEARD_RATE * 60L * 10;

// `text` without the "<unk>" a model writes for a letter its tokens do not have. Parakeet's have no "ς", which ends every
// third word of Greek: at the end of a Greek word it is that letter.
std::string without_unknown(std::string text) {
    static const std::string unknown = "<unk>";
    for (size_t at = 0; (at = text.find(unknown, at)) != std::string::npos;) {
        text.erase(at, unknown.size());
        const auto byte = [&](size_t i) { return static_cast<unsigned char>(text[i]); };
        // the letters of Greek are two bytes in UTF-8, the first 0xCE or 0xCF
        const bool greek = at >= 2 && (byte(at - 2) == 0xCE || byte(at - 2) == 0xCF);
        const bool ends = at == text.size() || (byte(at) < 0x80 && !isalnum(byte(at)));
        if (greek && ends) {
            text.insert(at, "\xCF\x82");
        }
    }
    return text;
}

// Writes down what was said, a request at a time, as quickai-whisper does with a whisper model; 0 when its input ended.
// The model tells the language itself. It is an Omnilingual ASR model (`model`: a CTC model of sherpa-onnx's), or one of
// NVIDIA NeMo's transducers (`encoder`, `decoder` and `joiner`: Parakeet TDT), one or the other.
int hear(const std::string & model, const std::string & encoder, const std::string & decoder,
         const std::string & joiner, const std::string & tokens) {
    const bool transducer = !encoder.empty() && !decoder.empty() && !joiner.empty();
    const bool some = !encoder.empty() || !decoder.empty() || !joiner.empty();
    if (tokens.empty() || model.empty() != transducer || some != transducer) {
        return usage(2);
    }
    for (const std::string * file : {&model, &encoder, &decoder, &joiner, &tokens}) {
        if (!file->empty() && !file_exists(*file)) {
            say("{\"ready\":false,\"error\":" + json("no file " + *file) + "}");
            return 1;
        }
    }
    SherpaOnnxOfflineRecognizerConfig config;
    memset(&config, 0, sizeof config);
    config.feat_config.sample_rate = HEARD_RATE;
    config.feat_config.feature_dim = 80;
    if (transducer) {
        config.model_config.transducer.encoder = encoder.c_str();
        config.model_config.transducer.decoder = decoder.c_str();
        config.model_config.transducer.joiner = joiner.c_str();
        config.model_config.model_type = "nemo_transducer";
    } else {
        config.model_config.omnilingual.model = model.c_str();
    }
    config.model_config.tokens = tokens.c_str();
    config.model_config.num_threads = threads;
    config.model_config.debug = verbose ? 1 : 0;
    config.model_config.provider = "cpu";
    config.decoding_method = "greedy_search";
    const auto loading = std::chrono::steady_clock::now();
    const SherpaOnnxOfflineRecognizer * recognizer =
        made_or_null([&] { return SherpaOnnxCreateOfflineRecognizer(&config); });
    if (!recognizer) {
        say("{\"ready\":false,\"error\":" + json("the speech model could not be loaded: " + (transducer ? encoder : model)) + "}");
        return 1;
    }
    note("speech model loaded in %.2f s",
         std::chrono::duration<double>(std::chrono::steady_clock::now() - loading).count());
    say(std::string("{\"ready\":true,\"version\":") + json(QUICKAI_VOICE_VERSION) + ",\"sherpa_onnx\":" +
        json(SherpaOnnxGetVersionStr()) + "}");

    std::string line;
    bool too_long = false;
    std::vector<float> samples;
    while (read_line(line, too_long)) {
        if (line.empty() && !too_long) {
            continue;
        }
        if (line == "quit") {
            break;
        }
        char verb[16] = {0};
        char language[16] = {0};
        long long id = 0;
        long count = 0;
        if (too_long || sscanf(line.c_str(), "%15s %lld %ld %15s", verb, &id, &count, language) != 4 ||
            strcmp(verb, "transcribe") != 0) {
            // a line that is not a request: what follows it cannot be told from samples
            say("{\"id\":null,\"error\":" + json("not a request: " + line.substr(0, 80)) + "}");
            break;
        }
        if (count < 0 || count > MOST_SAMPLES) {
            say(id_json(id) + ",\"error\":\"too many samples\"}");
            break;
        }
        samples.resize(static_cast<size_t>(count));
        if (count > 0 && fread(samples.data(), sizeof(float), samples.size(), stdin) != samples.size()) {
            say(id_json(id) + ",\"error\":\"the samples ended early\"}");
            break;
        }
        const std::string lang = language;
        const std::string heard = lang == "auto" ? "null" : json(lang);
        const auto started = std::chrono::steady_clock::now();
        std::string text;
        if (count >= SHORTEST) {
            const SherpaOnnxOfflineStream * stream = SherpaOnnxCreateOfflineStream(recognizer);
            if (!stream) {
                say(id_json(id) + ",\"error\":\"the speech could not be written down\"}");
                continue;
            }
            SherpaOnnxAcceptWaveformOffline(stream, HEARD_RATE, samples.data(), static_cast<int32_t>(count));
            SherpaOnnxDecodeOfflineStream(recognizer, stream);
            const SherpaOnnxOfflineRecognizerResult * result = SherpaOnnxGetOfflineStreamResult(stream);
            if (result && result->text) {
                text = without_unknown(result->text);
            }
            if (result) {
                SherpaOnnxDestroyOfflineRecognizerResult(result);
            }
            SherpaOnnxDestroyOfflineStream(stream);
        }
        const long ms = static_cast<long>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count());
        note("%.2f s of speech written down in %ld ms", static_cast<double>(count) / HEARD_RATE, ms);
        say(id_json(id) + ",\"text\":" + json(text) + ",\"language\":" + heard + ",\"ms\":" + std::to_string(ms) + "}");
    }
    SherpaOnnxDestroyOfflineRecognizer(recognizer);
    return 0;
}


// ---- the wake word (--wake) -----------------------------------------------------------------------------------------

// the most a stretch of sound may bring at once (a minute), and the thresholds `score` tries, low to high
constexpr long MOST_PIECE = HEARD_RATE * 60L;
constexpr float SCORE_STEP = 0.05f;
constexpr int SCORE_STEPS = 19;

struct Spotter {
    const SherpaOnnxKeywordSpotter * kws = nullptr;
    // the model's tokens: sherpa-onnx ends the program on a keyword with any other, so they are checked first
    std::set<std::string> known;
    // the keywords QuickAI gave, a line each (tokens, `:boost`, `@label`), without a threshold: `begin` and `score`
    // add theirs
    std::string keywords;
};

// `keywords` with the threshold `threshold` on each line (sherpa-onnx's `#threshold`)
std::string with_threshold(const std::string & keywords, float threshold) {
    std::string out;
    char t[32];
    snprintf(t, sizeof t, " #%.3f", threshold);
    size_t start = 0;
    while (start < keywords.size()) {
        size_t end = keywords.find('\n', start);
        if (end == std::string::npos) {
            end = keywords.size();
        }
        std::string line = keywords.substr(start, end - start);
        start = end + 1;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        // the label (`@…`) stays last
        const size_t at = line.find(" @");
        if (at == std::string::npos) {
            line += t;
        } else {
            line.insert(at, t);
        }
        out += line + "\n";
    }
    return out;
}

// What the stream has found since it was last asked: each keyword said as a line, and the stream reset after it. `at`
// is how much of the stretch it had been given when it found the word (`fed` samples): the word ended before that, by
// about the model's chunk (a few tenths of a second). The tokens' own times are not used: sherpa-onnx starts their clock
// again after a pause inside the stretch (1.13.8), so they do not say where in the stretch the word was.
void tell_woken(Spotter & s, const SherpaOnnxOnlineStream * stream, long fed) {
    while (SherpaOnnxIsKeywordStreamReady(s.kws, stream)) {
        SherpaOnnxDecodeKeywordStream(s.kws, stream);
        const SherpaOnnxKeywordResult * r = SherpaOnnxGetKeywordResult(s.kws, stream);
        if (r && r->keyword && r->keyword[0] != '\0') {
            const double at = static_cast<double>(fed) / HEARD_RATE;
            char when[32];
            snprintf(when, sizeof when, "%.3f", at);
            say(std::string("{\"woke\":") + json(r->keyword) + ",\"at\":" + when + "}");
            SherpaOnnxResetKeywordStream(s.kws, stream);
        }
        if (r) {
            SherpaOnnxDestroyKeywordResult(r);
        }
    }
}

// Why sherpa-onnx could not spot `keywords` (it would end the program), or "" when it can: each line is tokens of the
// model, then `:boost` and `@label` (a label without spaces) if any.
std::string unspottable(const Spotter & s, const std::string & keywords) {
    size_t start = 0;
    int lines = 0;
    while (start < keywords.size()) {
        size_t end = keywords.find('\n', start);
        if (end == std::string::npos) {
            end = keywords.size();
        }
        const std::string line = keywords.substr(start, end - start);
        start = end + 1;
        size_t at = 0;
        int tokens = 0;
        bool tail = false;
        while (at < line.size()) {
            while (at < line.size() && (line[at] == ' ' || line[at] == '\r')) {
                ++at;
            }
            size_t stop = line.find(' ', at);
            if (stop == std::string::npos) {
                stop = line.size();
            }
            std::string word = line.substr(at, stop - at);
            at = stop;
            while (!word.empty() && word.back() == '\r') {
                word.pop_back();
            }
            if (word.empty()) {
                continue;
            }
            if (word[0] == ':' || word[0] == '@') {
                tail = true;
                if (word[0] == ':' && atof(word.c_str() + 1) <= 0.0) {
                    return "a boost is a number above 0: " + word;
                }
                continue;
            }
            if (word[0] == '#') {
                return "a threshold is given with begin, not in the keywords";
            }
            if (tail) {
                return "nothing may follow a label or a boost but another: " + word;
            }
            if (s.known.count(word) == 0) {
                return "the model has no token " + word;
            }
            ++tokens;
        }
        if (tokens > 0) {
            ++lines;
        } else if (line.find_first_not_of(" \r") != std::string::npos) {
            return "a keyword without tokens: " + line.substr(0, 40);
        }
    }
    return lines > 0 ? "" : "no keywords";
}

// Reads `count` samples after a request line; false when they ended early (said).
bool read_samples(std::vector<float> & samples, long count) {
    samples.resize(static_cast<size_t>(count));
    if (count > 0 && fread(samples.data(), sizeof(float), samples.size(), stdin) != samples.size()) {
        say("{\"error\":\"the samples ended early\"}");
        return false;
    }
    return true;
}

// Listens for a wake word in stretches of sound QuickAI gives (it keeps the microphone, and gives only the stretches
// where someone may be talking), with a keyword-spotting model of sherpa-onnx (a small streaming transducer). The
// requests, a line each:
//   keywords <bytes>, then <bytes> bytes of keyword lines (tokens of the model, `:boost`, `@label`)
//             -> {"keywords":true} or {"keywords":false,"error":"..."}
//   begin <threshold>   a stretch begins: what follows is heard from its start, at that threshold (0 to 1, higher
//                       wakes less often)
//   audio <samples>, then <samples> samples of 16 kHz mono as 32-bit floats -> {"woke":"<label>","at":1.24} for each
//                       keyword heard, `at` the seconds of the stretch it had been given then (the word ended
//                       a little before)
//   end       the stretch ended: what is left is heard -> {"ended":true}
//   spell <samples>, then the samples: what the model hears in them, as text and as its tokens (QuickAI learns how a
//                       person says the word) -> {"spelt":"SABASTIAN","tokens":["▁SA","B","AS","T","IAN"]}
//   score <samples>, then the samples: the highest threshold at which a recording wakes it -> {"score":0.45}, 0 when
//             none (Settings' Try it)
//   quit, or the end of the input, ends it.
int wake(const std::string & encoder, const std::string & decoder, const std::string & joiner,
         const std::string & tokens) {
    if (encoder.empty() || decoder.empty() || joiner.empty() || tokens.empty()) {
        return usage(2);
    }
    for (const std::string * file : {&encoder, &decoder, &joiner, &tokens}) {
        if (!file_exists(*file)) {
            say("{\"ready\":false,\"error\":" + json("no file " + *file) + "}");
            return 1;
        }
    }
    SherpaOnnxKeywordSpotterConfig config;
    memset(&config, 0, sizeof config);
    config.feat_config.sample_rate = HEARD_RATE;
    config.feat_config.feature_dim = 80;
    config.model_config.transducer.encoder = encoder.c_str();
    config.model_config.transducer.decoder = decoder.c_str();
    config.model_config.transducer.joiner = joiner.c_str();
    config.model_config.tokens = tokens.c_str();
    config.model_config.num_threads = threads;
    config.model_config.debug = verbose ? 1 : 0;
    config.model_config.provider = "cpu";
    config.max_active_paths = 4;
    config.num_trailing_blanks = 1;
    config.keywords_score = 1.0f;
    config.keywords_threshold = 0.25f;
    Spotter s;
    {
        // tokens.txt: a token and its number on each line
        FILE * f = fopen(tokens.c_str(), "rb");
        char buf[512];
        while (f && fgets(buf, sizeof buf, f)) {
            std::string t = buf;
            const size_t space = t.find_last_of(' ');
            if (space != std::string::npos && space > 0) {
                s.known.insert(t.substr(0, space));
            }
        }
        if (f) {
            fclose(f);
        }
    }
    // sherpa-onnx wants keywords to start with: a token of the model said eight times over, which never comes (the
    // streams QuickAI begins have its own keywords)
    std::string placeholder;
    for (const std::string & t : s.known) {
        if (!t.empty() && t[0] != '<') {
            for (int i = 0; i < 8; ++i) {
                placeholder += t + " ";
            }
            placeholder += "@none\n";
            break;
        }
    }
    if (placeholder.empty()) {
        say("{\"ready\":false,\"error\":" + json("no tokens in " + tokens) + "}");
        return 1;
    }
    config.keywords_buf = placeholder.c_str();
    config.keywords_buf_size = static_cast<int32_t>(placeholder.size());
    s.kws = made_or_null([&] { return SherpaOnnxCreateKeywordSpotter(&config); });
    if (!s.kws) {
        say("{\"ready\":false,\"error\":" + json("the wake-word model could not be loaded: " + encoder) + "}");
        return 1;
    }
    say(std::string("{\"ready\":true,\"version\":") + json(QUICKAI_VOICE_VERSION) + ",\"sherpa_onnx\":" +
        json(SherpaOnnxGetVersionStr()) + "}");

    // `spell`: the same model as a recognizer, made the first time it is asked (QuickAI learns how a person says the
    // word from the tokens the model hears in their recordings)
    const SherpaOnnxOnlineRecognizer * recognizer = nullptr;
    auto spell = [&](const std::vector<float> & heard, long n) -> std::string {
        if (!recognizer) {
            SherpaOnnxOnlineRecognizerConfig rc;
            memset(&rc, 0, sizeof rc);
            rc.feat_config.sample_rate = HEARD_RATE;
            rc.feat_config.feature_dim = 80;
            rc.model_config.transducer.encoder = encoder.c_str();
            rc.model_config.transducer.decoder = decoder.c_str();
            rc.model_config.transducer.joiner = joiner.c_str();
            rc.model_config.tokens = tokens.c_str();
            rc.model_config.num_threads = threads;
            rc.model_config.provider = "cpu";
            rc.decoding_method = "modified_beam_search";
            rc.max_active_paths = 4;
            recognizer = made_or_null([&] { return SherpaOnnxCreateOnlineRecognizer(&rc); });
            if (!recognizer) {
                return "{\"error\":\"the model could not be loaded to spell with\"}";
            }
        }
        const SherpaOnnxOnlineStream * st = SherpaOnnxCreateOnlineStream(recognizer);
        if (!st) {
            return "{\"error\":\"spell: no stream\"}";
        }
        SherpaOnnxOnlineStreamAcceptWaveform(st, HEARD_RATE, heard.data(), static_cast<int32_t>(n));
        std::vector<float> tail(HEARD_RATE / 2, 0.0f);
        SherpaOnnxOnlineStreamAcceptWaveform(st, HEARD_RATE, tail.data(), static_cast<int32_t>(tail.size()));
        SherpaOnnxOnlineStreamInputFinished(st);
        while (SherpaOnnxIsOnlineStreamReady(recognizer, st)) {
            SherpaOnnxDecodeOnlineStream(recognizer, st);
        }
        const SherpaOnnxOnlineRecognizerResult * r = SherpaOnnxGetOnlineStreamResult(recognizer, st);
        std::string out = "{\"spelt\":" + json(r && r->text ? r->text : "") + ",\"tokens\":[";
        for (int32_t i = 0; r && i < r->count; ++i) {
            // a token that begins a word begins with a space here, and with ▁ in tokens.txt
            std::string t = r->tokens_arr[i];
            if (!t.empty() && t[0] == ' ') {
                t = "\xe2\x96\x81" + t.substr(1);
            }
            out += (i ? "," : "") + json(t);
        }
        out += "]}";
        if (r) {
            SherpaOnnxDestroyOnlineRecognizerResult(r);
        }
        SherpaOnnxDestroyOnlineStream(st);
        return out;
    };

    const SherpaOnnxOnlineStream * stream = nullptr;
    long fed = 0;
    std::string line;
    bool too_long = false;
    std::vector<float> samples;
    auto finish = [&]() {
        if (stream) {
            SherpaOnnxDestroyOnlineStream(stream);
            stream = nullptr;
        }
    };
    while (read_line(line, too_long)) {
        if (line.empty() && !too_long) {
            continue;
        }
        if (line == "quit") {
            break;
        }
        char verb[16] = {0};
        char arg[32] = {0};
        if (too_long || sscanf(line.c_str(), "%15s %31s", verb, arg) < 1) {
            say("{\"error\":" + json("not a request: " + line.substr(0, 80)) + "}");
            break;
        }
        const std::string v = verb;
        long long n = 0;
        if (v == "keywords") {
            if (!integer(arg, n) || n < 0 || n > static_cast<long long>(LONGEST_LINE)) {
                say("{\"error\":\"keywords: a length\"}");
                break;
            }
            std::string text(static_cast<size_t>(n), '\0');
            if (n > 0 && fread(&text[0], 1, text.size(), stdin) != text.size()) {
                say("{\"error\":\"the keywords ended early\"}");
                break;
            }
            const std::string why = unspottable(s, text);
            if (!why.empty()) {
                say("{\"keywords\":false,\"error\":" + json(why) + "}");
                continue;
            }
            s.keywords = text;
            say("{\"keywords\":true}");
        } else if (v == "begin") {
            finish();
            const float threshold = std::min(0.99f, std::max(0.01f, static_cast<float>(atof(arg))));
            if (s.keywords.empty()) {
                say("{\"error\":\"no keywords yet\"}");
                continue;
            }
            fed = 0;
            stream = SherpaOnnxCreateKeywordStreamWithKeywords(s.kws, with_threshold(s.keywords, threshold).c_str());
            if (!stream) {
                say("{\"error\":\"the stretch could not begin\"}");
            }
        } else if (v == "audio") {
            if (!integer(arg, n) || n < 0 || n > MOST_PIECE) {
                say("{\"error\":\"audio: too many samples\"}");
                break;
            }
            if (!read_samples(samples, static_cast<long>(n))) {
                break;
            }
            if (stream && n > 0) {
                SherpaOnnxOnlineStreamAcceptWaveform(stream, HEARD_RATE, samples.data(), static_cast<int32_t>(n));
                fed += static_cast<long>(n);
                tell_woken(s, stream, fed);
            }
        } else if (v == "end") {
            if (stream) {
                // a little silence lets the last frames through the model
                std::vector<float> tail(HEARD_RATE / 4, 0.0f);
                SherpaOnnxOnlineStreamAcceptWaveform(stream, HEARD_RATE, tail.data(), static_cast<int32_t>(tail.size()));
                SherpaOnnxOnlineStreamInputFinished(stream);
                tell_woken(s, stream, fed);
            }
            finish();
            say("{\"ended\":true}");
        } else if (v == "spell") {
            if (!integer(arg, n) || n < 0 || n > MOST_PIECE) {
                say("{\"error\":\"spell: too many samples\"}");
                break;
            }
            if (!read_samples(samples, static_cast<long>(n))) {
                break;
            }
            say(spell(samples, static_cast<long>(n)));
        } else if (v == "score") {
            if (!integer(arg, n) || n < 0 || n > MOST_PIECE) {
                say("{\"error\":\"score: too many samples\"}");
                break;
            }
            if (!read_samples(samples, static_cast<long>(n))) {
                break;
            }
            if (s.keywords.empty()) {
                say("{\"error\":\"no keywords yet\"}");
                continue;
            }
            // a stream for each threshold, all fed the same; the highest that woke is the score
            std::vector<const SherpaOnnxOnlineStream *> streams;
            for (int i = 1; i <= SCORE_STEPS; ++i) {
                streams.push_back(
                    SherpaOnnxCreateKeywordStreamWithKeywords(s.kws, with_threshold(s.keywords, i * SCORE_STEP).c_str()));
            }
            std::vector<float> tail(HEARD_RATE / 4, 0.0f);
            float best = 0.0f;
            for (int i = 0; i < SCORE_STEPS; ++i) {
                const SherpaOnnxOnlineStream * st = streams[static_cast<size_t>(i)];
                if (!st) {
                    continue;
                }
                SherpaOnnxOnlineStreamAcceptWaveform(st, HEARD_RATE, samples.data(), static_cast<int32_t>(n));
                SherpaOnnxOnlineStreamAcceptWaveform(st, HEARD_RATE, tail.data(), static_cast<int32_t>(tail.size()));
                SherpaOnnxOnlineStreamInputFinished(st);
                bool woke = false;
                while (SherpaOnnxIsKeywordStreamReady(s.kws, st)) {
                    SherpaOnnxDecodeKeywordStream(s.kws, st);
                    const SherpaOnnxKeywordResult * r = SherpaOnnxGetKeywordResult(s.kws, st);
                    if (r && r->keyword && r->keyword[0] != '\0') {
                        woke = true;
                        SherpaOnnxResetKeywordStream(s.kws, st);
                    }
                    if (r) {
                        SherpaOnnxDestroyKeywordResult(r);
                    }
                }
                if (woke) {
                    best = (i + 1) * SCORE_STEP;
                }
                SherpaOnnxDestroyOnlineStream(st);
            }
            char out[48];
            snprintf(out, sizeof out, "{\"score\":%.2f}", best);
            say(out);
        } else {
            say("{\"error\":" + json("not a request: " + line.substr(0, 80)) + "}");
            break;
        }
    }
    finish();
    if (recognizer) {
        SherpaOnnxDestroyOnlineRecognizer(recognizer);
    }
    SherpaOnnxDestroyKeywordSpotter(s.kws);
    return 0;
}

// ---- the end --------------------------------------------------------------------------------------------------------

// set once run() has returned: the exit that follows is the program's own
std::atomic<bool> done{false};

// Called by exit(). espeak-ng calls exit(1) when it cannot read its data, and a voice's files can vanish after they were
// checked. exit() would go on to destroy the globals above while threads still wait on them, and in glibc a condition
// variable's end waits for those threads for ever. So the program ends here, before that. (A DLL of sherpa-onnx's on
// Windows has a C runtime of its own: its exit() does not come by here, and does not touch these globals either.)
void library_exit() {
    if (done) {
        return;
    }
    fputs("quickai-voice: a library ended the program (what it could not read is said above)\n", stderr);
    std::_Exit(1);
}

int run(int argc, char ** argv) {
#ifdef _WIN32
    // the sound files of play are bytes: no translation of line ends on either side
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    bool silent = false;
    bool threads_given = false;
    bool hearing = false;
    bool waking = false;
    std::string model, tokens, encoder, decoder, joiner;
    threads = static_cast<int>(std::min(8u, std::max(1u, std::thread::hardware_concurrency())));
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--version") {
            printf("quickai-voice %s (sherpa-onnx %s)\n", QUICKAI_VOICE_VERSION, SherpaOnnxGetVersionStr());
            return 0;
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::max(1, atoi(argv[++i]));
            threads_given = true;
        } else if (arg == "--verbose") {
            verbose = true;
        } else if (arg == "--no-sound") {
            silent = true;
        } else if (arg == "--hear") {
            hearing = true;
        } else if (arg == "--wake") {
            waking = true;
        } else if (arg == "--encoder" && i + 1 < argc) {
            encoder = argv[++i];
        } else if (arg == "--decoder" && i + 1 < argc) {
            decoder = argv[++i];
        } else if (arg == "--joiner" && i + 1 < argc) {
            joiner = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model = argv[++i];
        } else if (arg == "--tokens" && i + 1 < argc) {
            tokens = argv[++i];
        } else if (arg == "-h" || arg == "--help") {
            return usage(0);
        } else {
            fprintf(stderr, "quickai-voice: %s is not an option\n\n", arg.c_str());
            return usage(2);
        }
    }
    if (hearing) {
        return hear(model, encoder, decoder, joiner, tokens);
    }
    if (waking) {
        // a wake word is listened for on one thread: it runs all the time, and must cost little
        threads = threads_given ? threads : 1;
        return wake(encoder, decoder, joiner, tokens);
    }
    if (!model.empty() || !tokens.empty()) {
        fprintf(stderr, "quickai-voice: --model and --tokens are for --hear\n\n");
        return usage(2);
    }

    std::string sound_error;
    player.sound = start_sound(silent, sound_error);
    if (!player.sound) {
        note("%s", sound_error.c_str());
    }
    say(std::string("{\"ready\":true,\"version\":") + json(QUICKAI_VOICE_VERSION) +
        ",\"sherpa_onnx\":" + json(SherpaOnnxGetVersionStr()) + ",\"sound\":" + (player.sound ? "true" : "false") +
        "}");

    std::thread maker(make_loop);
    std::thread playing;
    std::thread monitoring;
    if (player.sound) {
        playing = std::thread(play_loop);
        // a second of what is played, for `monitor on`
        monitor.has_ring = ma_pcm_rb_init(ma_format_f32, 1, RATE, nullptr, nullptr, &monitor.ring) == MA_SUCCESS;
        if (monitor.has_ring) {
            monitoring = std::thread(monitor_loop);
        }
    }

    std::string line;
    bool too_long = false;
    while (read_line(line, too_long)) {
        if (too_long) {
            say("{\"error\":\"a line longer than 1 MiB\"}");
            continue;
        }
        if (line.empty()) {
            continue;
        }
        if (line == "quit") {
            break;
        }
        if (line == "stop") {
            stop_all("{\"stopped\":true}");
            continue;
        }
        if (line == "monitor\ton" || line == "monitor\toff") {
            const bool on = line == "monitor\ton" && player.sound && monitor.has_ring;
            monitor.on = on;
            say(std::string("{\"monitor\":") + (on ? "true" : "false") + "}");
            continue;
        }
        const std::vector<std::string> f = fields(line, 4);
        const std::string & verb = f[0];
        if (verb == "load" && f.size() >= 2) {
            // the rest of the line is the object (a tab in it is the line's, not a field)
            std::map<std::string, std::string> given;
            std::string error;
            if (!parse_object(line.substr(5), given, error)) {
                say("{\"loaded\":false,\"error\":" + json(error) + "}");
                continue;
            }
            stop_all(nullptr);
            int speakers = 0, rate = 0;
            error = load_voice(given, speakers, rate);
            if (!error.empty()) {
                say("{\"loaded\":false,\"error\":" + json(error) + "}");
                continue;
            }
            say("{\"loaded\":true,\"speakers\":" + std::to_string(speakers) + ",\"rate\":" + std::to_string(rate) +
                "}");
            continue;
        }
        if (verb == "say" && f.size() == 5) {
            long long id = 0, speaker = 0;
            char * end = nullptr;
            const double speed = strtod(f[3].c_str(), &end);
            if (!integer(f[1], id) || !integer(f[2], speaker) || !end || *end != '\0' || !(speed > 0.0)) {
                say("{\"error\":" + json("not a request: " + line.substr(0, 80)) + "}");
                continue;
            }
            if (!player.sound) {
                say(id_json(id) + ",\"error\":" + json(sound_error) + "}");
                continue;
            }
            if (!has_voice.load()) {
                say(id_json(id) + ",\"error\":\"no voice is loaded\"}");
                continue;
            }
            owe(id);
            Job job;
            job.id = id;
            job.epoch = epoch.load();
            job.speaker = static_cast<int>(speaker);
            job.speed = static_cast<float>(std::min(3.0, std::max(0.25, speed)));
            job.text = f[4];
            give_job(std::move(job));
            continue;
        }
        if (verb == "play") {
            const std::vector<std::string> p = fields(line, 2);
            long long id = 0, bytes = 0;
            if (p.size() != 3 || !integer(p[1], id) || !integer(p[2], bytes) || bytes < 0 || bytes > LARGEST_FILE) {
                // what follows cannot be told from requests: it ends
                say("{\"error\":" + json("not a request: " + line.substr(0, 80)) + "}");
                break;
            }
            Job job;
            job.id = id;
            job.sound_file = true;
            job.bytes.resize(static_cast<size_t>(bytes));
            if (bytes > 0 && fread(job.bytes.data(), 1, job.bytes.size(), stdin) != job.bytes.size()) {
                say(id_json(id) + ",\"error\":\"the sound file ended early\"}");
                break;
            }
            if (!player.sound) {
                say(id_json(id) + ",\"error\":" + json(sound_error) + "}");
                continue;
            }
            owe(id);
            job.epoch = epoch.load();
            give_job(std::move(job));
            continue;
        }
        say("{\"error\":" + json("not a request: " + line.substr(0, 80)) + "}");
    }

    // the end: nothing more is made or heard
    epoch++;
    {
        std::lock_guard<std::mutex> lock(jobs_mu);
        jobs_closed = true;
        jobs.clear();
        jobs_changed.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(player.mu);
        player.quitting = true;
        player.changed.notify_all();
    }
    maker.join();
    if (playing.joinable()) {
        playing.join();
    }
    monitor.quitting = true;
    if (monitoring.joinable()) {
        monitoring.join();
    }
    if (player.sound) {
        ma_device_uninit(&player.device);
        if (monitor.has_ring) {
            ma_pcm_rb_uninit(&monitor.ring);
        }
        ma_pcm_rb_uninit(&player.ring);
        ma_context_uninit(&player.context);
    }
    std::lock_guard<std::mutex> lock(voice_mu);
    if (voice.tts) {
        SherpaOnnxDestroyOfflineTts(voice.tts);
        voice.tts = nullptr;
    }
    voice.mithi.reset();
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    // registered after the globals were made, so called before they are destroyed
    std::atexit(library_exit);
    const int code = run(argc, argv);
    done = true;
    return code;
}
