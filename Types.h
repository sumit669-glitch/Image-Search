// Types.h: shared data structures used across the image search pipeline.
#pragma once

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

// Stores one dataset image plus the feature data extracted from it.
struct ImageData
{
    std::string path;
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
};

// One node in the vocabulary tree. Leaf or target-level node IDs act as visual word IDs.
struct TreeNode
{
    cv::Mat centroid;
    std::vector<TreeNode*> children;
    bool isLeaf = false;
    int level = 0;
    int nodeId = -1;
};
