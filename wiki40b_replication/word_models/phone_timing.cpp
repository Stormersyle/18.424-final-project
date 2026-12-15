// Extract labeled phone intervals from a fixed-rate eSpeak-NG voice.
#include <cstdlib>
#include <espeak-ng/speak_lib.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Boundary {
    int ms;
    std::string phone;
};

std::vector<Boundary> boundaries;

int audio_callback(short*, int, espeak_EVENT* events) {
    if (!events) return 0;
    for (auto event = events; event->type != espeakEVENT_LIST_TERMINATED; ++event) {
        if (event->type == espeakEVENT_PHONEME) {
            std::size_t length = 0;
            while (length < sizeof(event->id.string) && event->id.string[length]) ++length;
            boundaries.push_back({event->audio_position, std::string(event->id.string, length)});
        } else if (event->type == espeakEVENT_END) {
            boundaries.push_back({event->audio_position, ""});
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: phone_timing voice < isolated_words.txt\n";
        return 2;
    }
    if (espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 500, nullptr,
                          espeakINITIALIZE_PHONEME_EVENTS | espeakINITIALIZE_PHONEME_IPA) < 0 ||
        espeak_SetVoiceByName(argv[1]) != EE_OK ||
        espeak_SetParameter(espeakRATE, 175, 0) != EE_OK) return 1;
    espeak_SetSynthCallback(audio_callback);
    std::string word;
    while (std::getline(std::cin, word)) {
        boundaries.clear();
        if (espeak_Synth(word.c_str(), word.size()+1, 0, POS_CHARACTER, 0,
                         espeakCHARS_UTF8 | espeakENDPAUSE, nullptr, nullptr) != EE_OK) return 1;
        for (std::size_t i = 0; i + 1 < boundaries.size(); ++i) {
            const auto& phone = boundaries[i];
            int duration = boundaries[i+1].ms - phone.ms;
            if (!phone.phone.empty() && phone.phone[0] != '_' && duration >= 5 && duration <= 350) {
                std::cout << phone.phone << '\t' << duration << '\n';
            }
        }
        std::cout << '\n';
    }
    return 0;
}
