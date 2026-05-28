// VocabularyTree.h: declares the hierarchical visual vocabulary model.
#pragma once

#include <opencv2/opencv.hpp>

#include <map>

#include "Types.h"

// Builds a hierarchical k-means tree used to quantize descriptors into visual words.
class VocabularyTree
{
public:
    // k controls branching, maxDepth limits tree depth, and minDescriptors avoids tiny clusters.
    VocabularyTree(
        int k = 10,
        int maxDepth = 6,
        int minDescriptors = 20);

    ~VocabularyTree();

    // Trains the tree from all dataset descriptors.
    void build(
        const cv::Mat& descriptors);

    // Sends one descriptor down to a leaf and returns that node ID.
    int traverse(
        const cv::Mat& descriptor) const;

    // Sends one descriptor down to a chosen depth; targetLevel controls visual-word granularity.
    int traverse(
        const cv::Mat& descriptor,
        int targetLevel,
        bool verbose = false) const;

    // Counts how many descriptors fall into each visual word.
    std::map<int, int> computeHistogram(
        const cv::Mat& descriptors,
        int targetLevel = 2) const;

    // Accessors used by the main pipeline and serializer.
    TreeNode* getRoot() const;
    void setRoot(
        TreeNode* root);

    // Tree statistics, useful while explaining or debugging the model.
    int countNodes() const;
    int countLeaves() const;
    int maxLevelReached() const;

private:
    // Recursive half of training: split descriptors into child clusters.
    void buildRecursive(
        TreeNode* node,
        const cv::Mat& descriptors,
        int level);

    // Owns TreeNode memory and deletes the whole subtree.
    void deleteRecursive(
        TreeNode* node);

    int countNodesRecursive(
        TreeNode* node) const;

    int countLeavesRecursive(
        TreeNode* node) const;

    int maxLevelReachedRecursive(
        TreeNode* node) const;

    int maxNodeIdRecursive(
        TreeNode* node) const;

    TreeNode* traverseRecursive(
        TreeNode* node,
        const cv::Mat& descriptor,
        int targetLevel,
        bool verbose) const;

private:
    int m_k;
    int m_maxDepth;
    int m_minDescriptors;
    int m_nextNodeId;

    TreeNode* m_root;
};
