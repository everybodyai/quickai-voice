// Mithi v2 Flash: ten voices that each read ten languages of India, run with onnxruntime. espeak-ng says how the words
// sound, and the model does the rest in four steps, each a graph of its own (models made by tools/mithi/export.py):
//   words  what the words mean, from their pieces
//   read   the sentence: its sounds, its words, who speaks and in which language
//   write  the melody, a sound at a time: how long, how high, how loud, and where a breath is taken
//   speak  the sound itself, at 24 kHz
// The graphs hold no weights: these are read from the files the model's makers publish, as they are.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

class Mithi {
public:
    static constexpr int RATE = 24000;
    static constexpr int SPEAKERS = 10;

    // The files that have to be in its folder.
    static const std::vector<std::string> & files();
    // Whether it reads the language, a code such as "ml".
    static bool reads(const std::string & language);

    // `graphs`: the folder of the four graphs; `folder`: that of the makers' files. Throws std::exception.
    Mithi(const std::string & graphs, const std::string & folder, const std::string & espeak_data,
          const std::string & language, int threads);
    ~Mithi();

    // A sentence as sound, or nothing once `go_on` says no. Throws std::exception.
    std::vector<float> say(const std::string & text, int speaker, float speed, const std::function<bool()> & go_on);

    // What it makes of a text, for the tests: the sounds' ids, and the pieces of its words (0 between two words).
    void explain(const std::string & text, std::vector<int64_t> & sounds, std::vector<int64_t> & pieces);

private:
    struct Inside;
    std::unique_ptr<Inside> in;
};
