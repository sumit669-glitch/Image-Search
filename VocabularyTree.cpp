// VocabularyTree.cpp: implements hierarchical k-means visual vocabulary training.
#include "VocabularyTree.h"

#include <algorithm>
#include <cfloat>
#include <iostream>

// Creates a vocabulary tree configuration but does not train it yet.
VocabularyTree::VocabularyTree(
    int k,
    int maxDepth,
    int minDescriptors)
    : m_k(k),
      m_maxDepth(maxDepth),
      m_minDescriptors(std::max(1, minDescriptors)),
      m_nextNodeId(0),
      m_root(nullptr)
{
}

// Frees all dynamically allocated tree nodes.
VocabularyTree::~VocabularyTree()
{
    deleteRecursive(m_root);
}

// Starts training from the full descriptor matrix collected from all dataset images.
void VocabularyTree::build(
    const cv::Mat& descriptors)
{
    // An empty descriptor set cannot produce visual words.
    if(descriptors.empty())
    {
        std::cerr
            << "No descriptors found"
            << std::endl;
        return;
    }

    deleteRecursive(m_root);
    m_root = nullptr;
    m_nextNodeId = 0;

    m_root = new TreeNode();
    m_root->level = 0;

    // The root contains all descriptors; recursive calls split them into clusters.
    buildRecursive(
        m_root,
        descriptors,
        0);
}

// Recursively clusters descriptors and turns clusters into child tree nodes.
void VocabularyTree::buildRecursive(
    TreeNode* node,
    const cv::Mat& descriptors,
    int level)
{
    // Assign every node a stable ID; these IDs become visual-word IDs in histograms.
    if(node->nodeId < 0)
    {
        node->nodeId =
            m_nextNodeId++;
    }

    // std::cout
    //     << "Building level "
    //     << level
    //     << " with "
    //     << descriptors.rows
    //     << " descriptors"
    //     << std::endl;

    // Stop when the configured depth has been reached.
    if(level >= m_maxDepth)
    {
        node->isLeaf = true;

        // std::cout
        //     << "Leaf created at level "
        //     << level
        //     << std::endl;

        return;
    }

    cv::Mat floatDescriptors;
    // k-means expects floating point samples, while ORB descriptors are binary bytes.
    descriptors.convertTo(
        floatDescriptors,
        CV_32F);

    cv::Mat labels;
    cv::Mat centers;

    // Avoid asking k-means for more clusters than the descriptor count can support.
    int maxClusterCount =
        std::min(
            m_k,
            descriptors.rows / m_minDescriptors);

    // Fewer than two clusters means this node cannot split further.
    if(maxClusterCount < 2)
    {
        node->isLeaf = true;

        // std::cout
        //     << "Leaf created at level "
        //     << level
        //     << std::endl;

        return;
    }

    int clusterCount = 0;
    std::vector<cv::Mat> childDescriptors;

    // Try larger branching factors first, then reduce until clusters are healthy.
    for(int candidateCount = maxClusterCount;
        candidateCount >= 2;
        --candidateCount)
    {
        // k-means groups descriptors by appearance; each center becomes a child centroid.
        cv::kmeans(
            floatDescriptors,
            candidateCount,
            labels,
            cv::TermCriteria(
                cv::TermCriteria::EPS +
                    cv::TermCriteria::MAX_ITER,
                100,
                0.1),
            3,
            cv::KMEANS_PP_CENTERS,
            centers);

        std::vector<cv::Mat> candidateDescriptors(
            candidateCount);

        // Split original descriptors according to the cluster label assigned by k-means.
        for(int i = 0;
            i < labels.rows;
            ++i)
        {
            int clusterId =
                labels.at<int>(i);

            candidateDescriptors[clusterId].push_back(
                descriptors.row(i));
        }

        int nonEmptyChildren = 0;
        bool hasSparseChild = false;

        // Reject split attempts that create empty or too-small child clusters.
        for(int i = 0;
            i < candidateCount;
            ++i)
        {
            if(candidateDescriptors[i].rows > 0)
            {
                ++nonEmptyChildren;

                if(candidateDescriptors[i].rows <
                   m_minDescriptors)
                {
                    hasSparseChild = true;
                }
            }
            else
            {
                hasSparseChild = true;
            }
        }

        // Accept the first candidate split with at least two usable child nodes.
        if(nonEmptyChildren >= 2 &&
           !hasSparseChild)
        {
            clusterCount = candidateCount;
            childDescriptors =
                std::move(candidateDescriptors);
            break;
        }
    }

    // If no clean split was found, this node becomes a leaf visual word.
    if(clusterCount < 2)
    {
        node->isLeaf = true;

        // std::cout
        //     << "Leaf created at level "
        //     << level
        //     << std::endl;

        return;
    }

    // Create one child node per accepted cluster and train that subtree.
    for(int i = 0;
        i < clusterCount;
        ++i)
    {
        if(childDescriptors[i].rows == 0)
        {
            continue;
        }

        TreeNode* child =
            new TreeNode();

        child->level =
            level + 1;

        child->centroid =
            centers.row(i).clone();

        node->children.push_back(child);

        buildRecursive(
            child,
            childDescriptors[i],
            level + 1);
    }
}

// Deletes a node and every node below it.
void VocabularyTree::deleteRecursive(
    TreeNode* node)
{
    if(node == nullptr)
    {
        return;
    }

    for(auto child : node->children)
    {
        deleteRecursive(child);
    }

    delete node;
}

// Returns the trained root node; nullptr means the tree has not been built.
TreeNode* VocabularyTree::getRoot() const
{
    return m_root;
}

// Replaces tree ownership, used when loading a serialized tree from disk.
void VocabularyTree::setRoot(
    TreeNode* root)
{
    if(m_root == root)
    {
        return;
    }

    deleteRecursive(m_root);
    m_root = root;
    m_nextNodeId =
        maxNodeIdRecursive(m_root) + 1;
}

// Counts every node in the vocabulary tree.
int VocabularyTree::countNodes() const
{
    return countNodesRecursive(m_root);
}

// Counts only terminal nodes, useful for checking available visual words.
int VocabularyTree::countLeaves() const
{
    return countLeavesRecursive(m_root);
}

// Reports the deepest level reached during training.
int VocabularyTree::maxLevelReached() const
{
    return maxLevelReachedRecursive(m_root);
}

// Recursive implementation for total node counting.
int VocabularyTree::countNodesRecursive(
    TreeNode* node) const
{
    if(node == nullptr)
    {
        return 0;
    }

    int count = 1;

    for(auto child : node->children)
    {
        count +=
            countNodesRecursive(child);
    }

    return count;
}

// Recursive implementation for leaf counting.
int VocabularyTree::countLeavesRecursive(
    TreeNode* node) const
{
    if(node == nullptr)
    {
        return 0;
    }

    if(node->isLeaf)
    {
        return 1;
    }

    int count = 0;

    for(auto child : node->children)
    {
        count +=
            countLeavesRecursive(child);
    }

    return count;
}

// Recursive implementation for finding the deepest node level.
int VocabularyTree::maxLevelReachedRecursive(
    TreeNode* node) const
{
    if(node == nullptr)
    {
        return 0;
    }

    int maxLevel =
        node->level;

    for(auto child : node->children)
    {
        maxLevel =
            std::max(
                maxLevel,
                maxLevelReachedRecursive(child));
    }

    return maxLevel;
}

// Finds the largest node ID so loaded trees can continue assigning IDs safely.
int VocabularyTree::maxNodeIdRecursive(
    TreeNode* node) const
{
    if(node == nullptr)
    {
        return -1;
    }

    int maxNodeId =
        node->nodeId;

    for(auto child : node->children)
    {
        maxNodeId =
            std::max(
                maxNodeId,
                maxNodeIdRecursive(child));
    }

    return maxNodeId;
}

// Traverses one descriptor all the way to the configured maximum depth.
int VocabularyTree::traverse(
    const cv::Mat& descriptor) const
{
    return traverse(
        descriptor,
        m_maxDepth,
        false);
}

// Traverses one descriptor until a leaf or the requested target level is reached.
int VocabularyTree::traverse(
    const cv::Mat& descriptor,
    int targetLevel,
    bool verbose) const
{
    TreeNode* leaf =
        traverseRecursive(
            m_root,
            descriptor,
            targetLevel,
            verbose);

    if(leaf == nullptr)
    {
        return -1;
    }

    return leaf->nodeId;
}

// Chooses the nearest child centroid at each level until the descriptor is quantized.
TreeNode* VocabularyTree::traverseRecursive(
    TreeNode* node,
    const cv::Mat& descriptor,
    int targetLevel,
    bool verbose) const
{
    // Null can happen if traversal is called before training.
    if(node == nullptr)
    {
        if(verbose)
        {
            // std::cout
            //     << "Traversal reached null node"
            //     << std::endl;
        }

        return nullptr;
    }

    if(verbose)
    {
        // std::cout
        //     << "Traversing node "
        //     << node->nodeId
        //     << " level "
        //     << node->level
        //     << std::endl;
    }

    // Target-level nodes are treated as visual words even if they have children.
    if(node->isLeaf ||
       node->level >= targetLevel)
    {
        if(verbose)
        {
            // std::cout
            //     << "Reached visual word node "
            //     << node->nodeId
            //     << " level "
            //     << node->level
            //     << std::endl;
        }

        return node;
    }

    cv::Mat floatDescriptor;
    // Match the type of centroids produced by k-means.
    descriptor.convertTo(
        floatDescriptor,
        CV_32F);

    double bestDistance = DBL_MAX;
    TreeNode* bestChild = nullptr;

    // Descend through the child whose centroid is closest in L2 distance.
    for(auto child : node->children)
    {
        double distance =
            cv::norm(
                floatDescriptor,
                child->centroid,
                cv::NORM_L2);

        if(verbose)
        {
            // std::cout
            //     << "Child node "
            //     << child->nodeId
            //     << " level "
            //     << child->level
            //     << " distance "
            //     << distance
            //     << std::endl;
        }

        if(distance < bestDistance)
        {
            bestDistance = distance;
            bestChild = child;
        }
    }

    return traverseRecursive(
        bestChild,
        floatDescriptor,
        targetLevel,
        verbose);
}

// Converts a set of descriptors into a bag-of-visual-words histogram.
std::map<int, int> VocabularyTree::computeHistogram(
    const cv::Mat& descriptors,
    int targetLevel) const
{
    std::map<int, int> histogram;

    if(descriptors.empty())
    {
        return histogram;
    }

    // Each descriptor votes for one visual word.
    for(int i = 0;
        i < descriptors.rows;
        ++i)
    {
        int wordId =
            traverse(
                descriptors.row(i),
                targetLevel,
                false);

        if(wordId >= 0)
        {
            histogram[wordId]++;
        }
    }

    return histogram;
}
