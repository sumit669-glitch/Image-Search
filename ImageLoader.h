// ImageLoader.h: declares the dataset path loading helper.
#pragma once

#include <string>
#include <vector>

// Collects image file paths from a dataset folder.
class ImageLoader
{
public:
    // Returns every regular file path in the folder; image decoding happens later.
    std::vector<std::string> loadImagePaths(
        const std::string& folderPath);
};
