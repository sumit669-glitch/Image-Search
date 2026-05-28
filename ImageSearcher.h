// ImageSearcher.h: declares similarity scoring and top-result search.
#pragma once

#include <map>
#include <utility>
#include <vector>

// Compares TF-IDF vectors and returns the most visually similar images.
class ImageSearcher
{
public:
    // Measures similarity between two sparse vectors; higher means more similar.
    double cosineSimilarity(
        const std::map<int, double>& a,
        const std::map<int, double>& b) const;

    // Scores every database image against the query and keeps the top N results.
    std::vector<std::pair<int, double>> search(
        const std::map<int, double>& queryVector,
        const std::vector<std::map<int, double>>& databaseVectors,
        int topN) const;
};
