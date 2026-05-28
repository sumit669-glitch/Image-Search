// InvertedIndex.h: declares the visual-word to image-ID lookup table.
#pragma once

#include <map>
#include <vector>

// Maps each visual word to the images that contain that word.
class InvertedIndex
{
public:
    // Adds one image's histogram entries into the word-to-image lookup table.
    void addImage(
        int imageId,
        const std::map<int, int>& histogram);

    // Returns the list of image IDs that contain a visual word.
    const std::vector<int>& getImages(
        int wordId) const;

    // Exposes the complete index for serialization and validation.
    const std::map<int,std::vector<int>>& getIndex() const;

    // Replaces the index after loading it from disk.
    void setIndex(const std::map<int,std::vector<int>>& index);

private:
    std::map<int, std::vector<int>> m_index;
};
