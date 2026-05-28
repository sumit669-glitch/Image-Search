// InvertedIndex.cpp: implements the visual-word posting list.
#include "InvertedIndex.h"

// Shared empty result avoids returning a reference to a temporary vector.
static const std::vector<int> emptyVector;

// Adds one image to the inverted index using its visual-word histogram.
void InvertedIndex::addImage(
    int imageId,
    const std::map<int, int>& histogram)
{
    // Each histogram key is a visual word that appeared in this image.
    for(const auto& entry : histogram)
    {
        int wordId =
            entry.first;

        m_index[wordId].push_back(imageId);
    }
}

// Looks up all images that contain the given visual word.
const std::vector<int>& InvertedIndex::getImages(
    int wordId) const
{
    auto it =
        m_index.find(wordId);

    if(it == m_index.end())
    {
        return emptyVector;
    }

    return it->second;
}

// Gives read-only access to the full index, mainly for saving and testing.
const std::map<
    int,
    std::vector<int>>&
InvertedIndex::getIndex() const
{
    return m_index;
}

// Replaces the current index with data loaded from disk.
void InvertedIndex::setIndex(
        const std::map<
            int,
            std::vector<int>>&
                index)
{
    m_index =
        index;
}
