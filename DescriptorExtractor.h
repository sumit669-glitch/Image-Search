// DescriptorExtractor.h: declares the ORB feature extraction helper.
#pragma once

#include <opencv2/opencv.hpp>

#include <vector>

// Wraps OpenCV ORB feature extraction so the rest of the project stays simple.
class DescriptorExtractor
{
public:
    // Finds ORB keypoints and produces one descriptor row for each detected keypoint.
    void extract(
        const cv::Mat& image,
        std::vector<cv::KeyPoint>& keypoints,
        cv::Mat& descriptors);
};
