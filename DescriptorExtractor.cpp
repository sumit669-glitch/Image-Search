// DescriptorExtractor.cpp: implements ORB keypoint and descriptor extraction.
#include "DescriptorExtractor.h"

// Extracts ORB features from one image.
void DescriptorExtractor::extract(
    const cv::Mat& image,
    std::vector<cv::KeyPoint>& keypoints,
    cv::Mat& descriptors)
{
    // ORB is fast and produces binary descriptors suitable for image matching.
    auto orb =
        cv::ORB::create();

    // OpenCV fills both outputs: keypoint locations and descriptor matrix rows.
    orb->detectAndCompute(
        image,
        cv::noArray(),
        keypoints,
        descriptors);
}
