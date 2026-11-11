// quickai-voice: answers read aloud for QuickAI, with a voice of sherpa-onnx (Kokoro, Kitten, Matcha or VITS; espeak-ng
// says the words a voice's lexicon lacks), and, with --hear, what a person said written down by a speech model of
// sherpa-onnx (Omnilingual ASR, for the languages whisper writes poorly).
//
// QuickAI starts it and keeps it running while answers are read: a voice is loaded once, and each sentence is a request
// on its input, made into sound one ahead of what plays and played on this computer's sound device. Its output says, in
// lines of JSON, when a sentence begins to be heard and when it has been. It opens the voice's files and the sound
// device, and no connection; no voice comes with it.
//
//   quickai-voice [--threads N] [--verbose] [--no-sound]
//   quickai-voice --hear --model <model.onnx> --tokens <tokens.txt> [--threads N] [--verbose]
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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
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
    const SherpaOnnxOfflineTts * tts = nullptr;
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
    if (kind == "kokoro") {
        needed = {"model", "voices", "tokens"};
    } else if (kind == "kitten") {
        needed = {"model", "voices", "tokens"};
    } else if (kind == "vits") {
        needed = {"model", "tokens"};
    } else if (kind == "matcha") {
        needed = {"acoustic_model", "vocoder", "tokens"};
    } else {
        return "no kind of voice " + kind + " (kokoro, kitten, matcha or vits)";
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
    const SherpaOnnxOfflineTts * made = SherpaOnnxCreateOfflineTts(&config);
    if (!made) {
        return "the voice could not be loaded (--verbose says why)";
    }
    std::lock_guard<std::mutex> lock(voice_mu);
    if (voice.tts) {
        SherpaOnnxDestroyOfflineTts(voice.tts);
    }
    voice.tts = made;
    voice.speakers = SherpaOnnxOfflineTtsNumSpeakers(made);
    voice.rate = SherpaOnnxOfflineTtsSampleRate(made);
    speakers = voice.speakers;
    rate = voice.rate;
    has_voice = true;
    note("%s voice loaded in %.2f s: %d speakers at %d Hz", kind.c_str(),
         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), voice.speakers, voice.rate);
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
            if (!voice.tts) {
                error = "no voice is loaded";
            } else if (voice.speakers > 0 && (job.speaker < 0 || job.speaker >= voice.speakers)) {
                error = "the voice has no speaker " + std::to_string(job.speaker) + " (0 to " +
                        std::to_string(voice.speakers - 1) + ")";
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
          "what a person said written down (--hear).\n"
          "\n"
          "  quickai-voice [--threads N] [--verbose] [--no-sound]\n"
          "  quickai-voice --hear --model <model.onnx> --tokens <tokens.txt> [--threads N] [--verbose]\n"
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

// Writes down what was said, a request at a time, with an Omnilingual ASR model (a CTC model of sherpa-onnx's, which
// tells the language itself), as quickai-whisper does with a whisper model; 0 when its input ended.
int hear(const std::string & model, const std::string & tokens) {
    if (model.empty() || tokens.empty()) {
        return usage(2);
    }
    for (const std::string * file : {&model, &tokens}) {
        if (!file_exists(*file)) {
            say("{\"ready\":false,\"error\":" + json("no file " + *file) + "}");
            return 1;
        }
    }
    SherpaOnnxOfflineRecognizerConfig config;
    memset(&config, 0, sizeof config);
    config.feat_config.sample_rate = HEARD_RATE;
    config.feat_config.feature_dim = 80;
    config.model_config.omnilingual.model = model.c_str();
    config.model_config.tokens = tokens.c_str();
    config.model_config.num_threads = threads;
    config.model_config.debug = verbose ? 1 : 0;
    config.model_config.provider = "cpu";
    config.decoding_method = "greedy_search";
    const auto loading = std::chrono::steady_clock::now();
    const SherpaOnnxOfflineRecognizer * recognizer = SherpaOnnxCreateOfflineRecognizer(&config);
    if (!recognizer) {
        say("{\"ready\":false,\"error\":" + json("the speech model could not be loaded: " + model) + "}");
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
                text = result->text;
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

}  // namespace

int main(int argc, char ** argv) {
#ifdef _WIN32
    // the sound files of play are bytes: no translation of line ends on either side
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    bool silent = false;
    bool hearing = false;
    std::string model, tokens;
    threads = static_cast<int>(std::min(8u, std::max(1u, std::thread::hardware_concurrency())));
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--version") {
            printf("quickai-voice %s (sherpa-onnx %s)\n", QUICKAI_VOICE_VERSION, SherpaOnnxGetVersionStr());
            return 0;
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::max(1, atoi(argv[++i]));
        } else if (arg == "--verbose") {
            verbose = true;
        } else if (arg == "--no-sound") {
            silent = true;
        } else if (arg == "--hear") {
            hearing = true;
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
        return hear(model, tokens);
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
    if (player.sound) {
        playing = std::thread(play_loop);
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
    if (player.sound) {
        ma_device_uninit(&player.device);
        ma_pcm_rb_uninit(&player.ring);
        ma_context_uninit(&player.context);
    }
    std::lock_guard<std::mutex> lock(voice_mu);
    if (voice.tts) {
        SherpaOnnxDestroyOfflineTts(voice.tts);
        voice.tts = nullptr;
    }
    return 0;
}
