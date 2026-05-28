// ImageSearcher.cpp: implements vector similarity and result ranking.
#include "ImageSearcher.h"

#include <algorithm>
#include <cmath>

// Computes cosine similarity between two sparse TF-IDF vectors.
double ImageSearcher::cosineSimilarity(
    const std::map<int, double>& a,
    const std::map<int, double>& b) const
{
    double dot = 0.0;
    double normA = 0.0;
    double normB = 0.0;

    // First vector norm: sum of squared weights.
    for(const auto& entry : a)
    {
        normA +=
            entry.second *
            entry.second;
    }

    // Second vector norm plus dot product for words that appear in both vectors.
    for(const auto& entry : b)
    {
        normB +=
            entry.second *
            entry.second;

        auto it =
            a.find(entry.first);

        if(it != a.end())
        {
            dot +=
                it->second *
                entry.second;
        }
    }

    normA =
        std::sqrt(normA);

    normB =
        std::sqrt(normB);

    // Empty or all-zero vectors cannot be compared meaningfully.
    if(normA == 0 ||
       normB == 0)
    {
        return 0.0;
    }

    return dot / (normA * normB);
}

// Scores each database image against the query and returns the highest scores.
std::vector<std::pair<int, double>> ImageSearcher::search(
    const std::map<int, double>& queryVector,
    const std::vector<std::map<int, double>>& databaseVectors,
    int topN) const
{
    std::vector<std::pair<int, double>> results;

    // Keep the database vector position as the image ID used in main.cpp.
    for(size_t i = 0;
        i < databaseVectors.size();
        ++i)
    {
        double score =
            cosineSimilarity(
                queryVector,
                databaseVectors[i]);

        results.push_back(
            {
                static_cast<int>(i),
                score
            });
    }

    // Sort descending so the most similar images come first.
    std::sort(
        results.begin(),
        results.end(),
        [](const auto& a, const auto& b)
        {
            return a.second > b.second;
        });

    // Drop lower-scoring results after the requested top N.
    if(results.size() > static_cast<size_t>(topN))
    {
        results.resize(topN);
    }

    return results;
}
