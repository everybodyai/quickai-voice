// What Mithi makes of each line of its input, before any sound: the sounds' ids, a tab, the ids of the words' pieces.
// tests/mithi.py compares them with what the makers' program says.
//   mithi-explain <graphs> <model> <espeak-ng-data> <language>
#include "mithi.h"

#include <iostream>

int main(int argc, char ** argv) {
    if (argc != 5) {
        return 2;
    }
    try {
        Mithi mithi(argv[1], argv[2], argv[3], argv[4], 4);
        for (std::string line; std::getline(std::cin, line);) {
            std::vector<int64_t> sounds, pieces;
            mithi.explain(line, sounds, pieces);
            for (int64_t s : sounds) {
                std::cout << s << ' ';
            }
            std::cout << '\t';
            for (int64_t p : pieces) {
                std::cout << p << ' ';
            }
            std::cout << std::endl;
        }
    } catch (const std::exception & e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
