// TFIDF.cpp: implements TF-IDF weighting for image histograms.
#include "TFIDF.h"

#include <cmath>

// Builds IDF weights from the complete set of image histograms.
void TFIDF::build(
    const std::vector<std::map<int, int>>& histograms)
{
    m_idf.clear();

    int totalImages =
        static_cast<int>(histograms.size());

    std::map<int, int> documentFrequency;

    // Count how many images contain each visual word.
    for(const auto& histogram : histograms)
    {
        for(const auto& entry : histogram)
        {
            documentFrequency[entry.first]++;
        }
    }

    // Rare visual words get larger weights than words found in many images.
    for(const auto& entry : documentFrequency)
    {
        int wordId =
            entry.first;

        int df =
            entry.second;

        m_idf[wordId] =
            std::log(
                static_cast<double>(totalImages) /
                df);
    }
}

// Converts one raw visual-word histogram into a normalized TF-IDF vector.
std::map<int, double> TFIDF::computeVector(
    const std::map<int, int>& histogram) const
{
    std::map<int, double> vector;

    int totalWords = 0;

    // Total count is used to normalize term frequency.
    for(const auto& entry : histogram)
    {
        totalWords +=
            entry.second;
    }

    if(totalWords == 0)
    {
        return vector;
    }

    // Weight every visual word by local frequency and global rarity.
    for(const auto& entry : histogram)
    {
        int wordId =
            entry.first;

        double tf =
            static_cast<double>(entry.second) /
            totalWords;

        double idf = 0.0;

        auto it =
            m_idf.find(wordId);

        if(it != m_idf.end())
        {
            idf =
                it->second;
        }

        vector[wordId] =
            tf * idf;
    }

    return vector;
}
