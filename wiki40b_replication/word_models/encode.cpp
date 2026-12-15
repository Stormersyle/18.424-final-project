// Build a train-only word dictionary and encode article-preserving token streams.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct StringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view text) const {
        return std::hash<std::string_view>{}(text);
    }
};

template<class T>
using WordMap = std::unordered_map<std::string, T, StringHash, std::equal_to<>>;

template<class Action>
void tokens(const std::string& line, Action visit) {
    std::string_view text(line);
    while (!text.empty()) {
        auto end = text.find(' ');
        if (end == std::string_view::npos) {
            visit(text);
            break;
        }
        if (end != 0) visit(text.substr(0, end));
        text.remove_prefix(end + 1);
    }
}

std::ifstream reader(const std::string& path) {
    std::ifstream source(path);
    if (!source) throw std::runtime_error("Cannot open " + path);
    return source;
}

std::ofstream writer(const std::string& path) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Cannot write " + path);
    return output;
}

std::uint64_t encode(const std::string& path, const std::string& out, const WordMap<std::uint16_t>& dictionary,
                     const WordMap<std::uint16_t>* selected, std::unordered_set<std::string, StringHash, std::equal_to<>>& seen) {
    auto source = reader(path);
    auto stream = writer(out + ".bin");
    std::ofstream labels;
    if (selected) labels = writer(out + "_types.bin");
    std::vector<std::uint16_t> buffer, type_buffer;
    buffer.reserve(131072);
    type_buffer.reserve(131072);
    std::uint64_t count = 0;
    std::string line;
    auto flush = [&] {
        stream.write(reinterpret_cast<const char*>(buffer.data()), buffer.size() * sizeof(std::uint16_t));
        if (selected) labels.write(reinterpret_cast<const char*>(type_buffer.data()), type_buffer.size() * sizeof(std::uint16_t));
        count += buffer.size();
        buffer.clear();
        type_buffer.clear();
    };
    while (std::getline(source, line)) {
        tokens(line, [&](std::string_view token) {
            auto known = dictionary.find(token);
            buffer.push_back(known == dictionary.end() ? 1 : known->second);
            if (selected) {
                if (token.find("<unk>") == std::string_view::npos && token.find("<s>") == std::string_view::npos &&
                    token.find("</s>") == std::string_view::npos && token.find("<pad>") == std::string_view::npos &&
                    !seen.contains(token)) seen.emplace(token);
                auto match = selected->find(token);
                type_buffer.push_back(match == selected->end() ? 0 : match->second);
            }
        });
        buffer.push_back(0);
        if (selected) type_buffer.push_back(0);
        if (buffer.size() >= 131072) flush();
    }
    flush();
    if (!stream || (selected && !labels)) throw std::runtime_error("Write failed for " + out);
    return count;
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("Usage: encode train.txt test.txt output_dir");
        std::string root = argv[3];
        WordMap<std::uint64_t> counts;
        std::string line;
        auto train = reader(argv[1]);
        while (std::getline(train, line)) {
            tokens(line, [&](std::string_view word) {
                auto existing = counts.find(word);
                if (existing != counts.end()) ++existing->second;
                else counts.emplace(word, 1);
            });
        }
        std::vector<const WordMap<std::uint64_t>::value_type*> ranked;
        ranked.reserve(counts.size());
        for (const auto& pair : counts) ranked.push_back(&pair);
        auto vocabulary_size = std::min<std::size_t>(65534, ranked.size());
        std::partial_sort(ranked.begin(), ranked.begin() + vocabulary_size, ranked.end(), [](auto a, auto b) {
            return a->second != b->second ? a->second > b->second : a->first < b->first;
        });
        WordMap<std::uint16_t> dictionary, selected;
        auto vocabulary = writer(root + "/vocabulary.txt");
        for (std::size_t i = 0; i < vocabulary_size; ++i) {
            dictionary.emplace(ranked[i]->first, i + 2);
            vocabulary << ranked[i]->first << '\n';
        }
        auto requested = reader(root + "/eval_types.txt");
        auto frequency = writer(root + "/candidate_counts.tsv");
        frequency << "word\ttrain_count\n";
        while (std::getline(requested, line)) {
            selected.emplace(line, selected.size() + 1);
            auto existing = counts.find(line);
            frequency << line << '\t' << (existing == counts.end() ? 0 : existing->second) << '\n';
        }
        std::unordered_set<std::string, StringHash, std::equal_to<>> seen;
        auto n_train = encode(argv[1], root + "/train", dictionary, nullptr, seen);
        auto n_test = encode(argv[2], root + "/test", dictionary, &selected, seen);
        auto denominator = static_cast<std::uint64_t>(seen.size());
        for (const auto& word : seen) {
            auto existing = counts.find(word);
            if (existing != counts.end()) denominator += existing->second;
        }
        auto manifest = writer(root + "/encoding.json");
        manifest << "{\"train_tokens\":" << n_train << ",\"test_tokens\":" << n_test
                 << ",\"zipf_denominator\":" << denominator << "}\n";
        std::cout << "Encoded " << n_train << " training tokens and " << n_test << " test tokens\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
