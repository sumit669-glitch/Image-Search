// TFIDF.h: declares visual-word histogram weighting.
#pragma once

#include <map>
#include <vector>

// Converts visual-word histograms into weighted sparse vectors.
class TFIDF
{
public:
    // Learns inverse-document-frequency weights from all image histograms.
    void build(
        const std::vector<std::map<int, int>>& histograms);

    // Applies TF-IDF weighting to one image/query histogram.
    std::map<int, double> computeVector(
        const std::map<int, int>& histogram) const;

private:
    std::map<int, double> m_idf;
};
