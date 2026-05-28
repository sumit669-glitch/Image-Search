// ImageLoader.cpp: implements dataset folder scanning.
#include "ImageLoader.h"

#if __has_include(<filesystem>)
#include <filesystem>
namespace fs = std::filesystem;
#else
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#endif

// Reads the dataset directory and returns candidate image paths.
std::vector<std::string> ImageLoader::loadImagePaths(
    const std::string& folderPath)
{
    std::vector<std::string> paths;

    // Only regular files are collected; cv::imread later decides if they are valid images.
    for(const auto& entry : fs::directory_iterator(folderPath))
    {
        if(fs::is_regular_file(entry.path()))
        {
            paths.push_back(entry.path().string());
        }
    }

    return paths;
}
