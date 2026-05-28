// main.cpp: wires together loading, feature extraction, indexing, search, and saving.
#include <opencv2/opencv.hpp>

#include <iostream>
#include <map>
#include <vector>

#if __has_include(<filesystem>)
#include <filesystem>
namespace fs = std::filesystem;
#else
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#endif

#include "DescriptorExtractor.h"
#include "ImageLoader.h"
#include "ImageSearcher.h"
#include "InvertedIndex.h"
#include "TFIDF.h"
#include "VocabularyTree.h"
#include "Serializer.h"

// Program entry point: builds the image-search pipeline and prints top matches.
int main(int argc, char* argv[])
{
    // Core objects are intentionally small wrappers around each project responsibility.
    ImageLoader loader;
    DescriptorExtractor extractor;
    InvertedIndex index;
    TFIDF tfidf;
    ImageSearcher searcher;
    Serializer serializer;
    VocabularyTree tree(10, 6, 20);

    fs::path datasetPath;
    fs::path queryImagePath;

    // Arguments:
    //   no args              -> use ./dataset and first dataset image as query
    //   one image arg        -> use ./dataset and that image as query
    //   dataset + query args -> use the given dataset folder and query image
    if(argc > 2)
    {
        datasetPath = fs::path(argv[1]);
        queryImagePath = fs::path(argv[2]);
    }
    else if(argc > 1)
    {
        fs::path argPath(argv[1]);

        if(fs::exists(argPath) && !fs::is_directory(argPath))
        {
            datasetPath = fs::current_path() / "dataset";
            queryImagePath = argPath;
        }
        else
        {
            datasetPath = argPath;
        }
    }
    else
    {
        datasetPath = fs::current_path() / "dataset";
    }

    // Fallback helps when running from a build directory instead of the project root.
    if(!fs::exists(datasetPath))
    {
        datasetPath =
            fs::current_path().parent_path() /
            "ImagesearchCon" /
            "dataset";
    }

    if(!fs::exists(datasetPath))
    {
        std::cerr
            << "Dataset folder not found: "
            << datasetPath.string()
            << std::endl;
        return 1;
    }

    // Load all candidate image file paths before decoding each image.
    auto imagePaths =
        loader.loadImagePaths(datasetPath.string());

    // std::cout
    //     << "Images found: "
    //     << imagePaths.size()
    //     << std::endl;

    cv::Mat allDescriptors;
    std::vector<ImageData> imageDatabase;

    // Build the in-memory image database and collect descriptors for tree training.
    for(const auto& path : imagePaths)
    {
        cv::Mat image =
            cv::imread(path);

        // Skip unreadable files so a non-image file in the folder does not stop the run.
        if(image.empty())
        {
            // std::cout
            //     << "Failed: "
            //     << path
            //     << std::endl;
            continue;
        }

        std::vector<cv::KeyPoint> keypoints;
        cv::Mat descriptors;

        // ORB descriptors are the raw local visual features for this image.
        extractor.extract(
            image,
            keypoints,
            descriptors);

        ImageData data;
        data.path = path;
        data.keypoints = keypoints;
        // Clone because descriptors is reused on every loop iteration.
        data.descriptors = descriptors.clone();

        imageDatabase.push_back(data);

        // std::cout
        //     << path
        //     << " -> Keypoints: "
        //     << keypoints.size()
        //     << " Descriptors: "
        //     << descriptors.rows
        //     << std::endl;

        // allDescriptors is the training set for the vocabulary tree.
        if(!descriptors.empty())
        {
            allDescriptors.push_back(descriptors);
        }
    }

    // std::cout
    //     << "\n========== Descriptor Summary =========="
    //     << std::endl;

    // std::cout
    //     << "Total descriptors: "
    //     << allDescriptors.rows
    //     << std::endl;

    // std::cout
    //     << "Descriptor dimension: "
    //     << allDescriptors.cols
    //     << std::endl;

    // std::cout
    //     << "Descriptor type: "
    //     << allDescriptors.type()
    //     << std::endl;

    if(imageDatabase.empty())
    {
        std::cerr
            << "No valid images loaded from dataset: "
            << datasetPath.string()
            << std::endl;
        return 1;
    }

    // Choose the query image: explicit query if supplied, otherwise the first dataset image.
    fs::path activeQueryPath = queryImagePath;

    if(activeQueryPath.empty())
    {
        activeQueryPath = imageDatabase[0].path;
        std::cout
            << "Using dataset first image as query: "
            << activeQueryPath.string()
            << std::endl;
    }
    else
    {
        std::cout
            << "Using query image: "
            << activeQueryPath.string()
            << std::endl;
    }

    cv::Mat queryImage =
        cv::imread(activeQueryPath.string());

    // Stop early if the query image cannot be read.
    if(queryImage.empty())
    {
        std::cerr
            << "Failed to load query image: "
            << activeQueryPath.string()
            << std::endl;
        return 1;
    }

    std::vector<cv::KeyPoint> queryKeypoints;
    cv::Mat queryDescriptors;

    // Query descriptors go through the same vocabulary and TF-IDF process as the dataset.
    extractor.extract(
        queryImage,
        queryKeypoints,
        queryDescriptors);

    if(queryDescriptors.empty())
    {
        std::cerr
            << "No descriptors extracted from query image: "
            << activeQueryPath.string()
            << std::endl;
        return 1;
    }

    // Train the vocabulary tree from every descriptor found in the dataset.
    tree.build(allDescriptors);

    TreeNode* root =
        tree.getRoot();

    // The rest of the pipeline only makes sense if tree training produced a root node.
    if(root)
    {
        // std::cout
        //     << "\nVocabulary tree root created"
        //     << std::endl;

        // std::cout
        //     << "\nTotal nodes: "
        //     << tree.countNodes()
        //     << std::endl;

        // std::cout
        //     << "Leaf nodes: "
        //     << tree.countLeaves()
        //     << std::endl;

        // std::cout
        //     << "Root level: "
        //     << root->level
        //     << std::endl;

        // std::cout
        //     << "Max level reached: "
        //     << tree.maxLevelReached()
        //     << std::endl;

        // Optional sanity traversal: sends one descriptor through the trained tree.
        if(!allDescriptors.empty())
        {
            int leafId =
                tree.traverse(
                    allDescriptors.row(0),
                    6,
                    false);

            (void)leafId;

            // std::cout
            //     << "Final leaf ID: "
            //     << leafId
            //     << std::endl;
        }

        std::vector<std::map<int, int>> imageHistograms;
        std::vector<std::map<int, double>> databaseVectors;

        // Convert each image's descriptors into a visual-word histogram.
        for(size_t i = 0;
            i < imageDatabase.size();
            ++i)
        {
            auto histogram =
                tree.computeHistogram(
                    imageDatabase[i].descriptors);

            imageHistograms.push_back(histogram);

            // The inverted index records which images contain each visual word.
            index.addImage(
                static_cast<int>(i),
                imageHistograms[i]);
        }

        // Learn IDF weights across the whole database.
        tfidf.build(imageHistograms);

        // Convert raw image histograms into weighted sparse vectors.
        for(const auto& histogram : imageHistograms)
        {
            databaseVectors.push_back(
                tfidf.computeVector(histogram));
        }

        auto queryHistogram =
            tree.computeHistogram(
                queryDescriptors);

        // Query vector is compared against every database vector.
        auto queryVector =
            tfidf.computeVector(
                queryHistogram);

        // std::cout
        //     << "\n===== Histogram Level 2 ====="
        //     << std::endl;

        if(!imageHistograms.empty())
        {
            for(const auto& entry : imageHistograms[0])
            {
                // std::cout
                //     << "Word "
                //     << entry.first
                //     << " -> "
                //     << entry.second
                //     << std::endl;
            }
        }

        // std::cout
        //     << "\n===== Inverted Index ====="
        //     << std::endl;

        if(!imageHistograms.empty() &&
           !imageHistograms[0].empty())
        {
            int sampleWord = -1;
            int maxFreq = 0;

            for(const auto& entry : imageHistograms[0])
            {
                if(entry.second > maxFreq)
                {
                    maxFreq = entry.second;
                    sampleWord = entry.first;
                }
            }

            const auto& images =
                index.getImages(sampleWord);

            // std::cout
            //     << "Word "
            //     << sampleWord
            //     << " appears in images: ";

            for(auto img : images)
            {
                // std::cout
                //     << img
                //     << " ";
            }

            // std::cout
            //     << std::endl;
        }

        // std::cout
        //     << "\n===== TF-IDF d-vector ====="
        //     << std::endl;

        if(!imageHistograms.empty())
        {
            auto dVector =
                tfidf.computeVector(
                    imageHistograms[0]);

            for(const auto& entry : dVector)
            {
                // std::cout
                //     << "Word "
                //     << entry.first
                //     << " -> "
                //     << entry.second
                //     << std::endl;
            }
        }

        std::cout
            << "\n===== Image Search ====="
            << std::endl;

        // Rank images by cosine similarity and print the top matches.
        if(!databaseVectors.empty())
        {
            auto results =
                searcher.search(
                    queryVector,
                    databaseVectors,
                    5);

            for(const auto& result : results)
            {
                int imageId =
                    result.first;

                double score =
                    result.second;

                std::cout
                    << "Image "
                    << imageId
                    << " score "
                    << score
                    << std::endl;

                if(imageId <
                   static_cast<int>(imageDatabase.size()))
                {
                    std::cout
                        << imageDatabase[imageId].path
                        << std::endl;
                }
            }
        }

        // Save artifacts so the trained tree and index can be reused or inspected.
        bool treeSaved =
            serializer.saveTree(
                tree,
                "tree.bin");

        bool indexSaved =
            serializer.saveIndex(
                index,
                "index.bin");

        VocabularyTree loadedTree(10, 6, 20);
        InvertedIndex loadedIndex;

        bool treeLoaded =
            serializer.loadTree(
                loadedTree,
                "tree.bin");

        bool indexLoaded =
            serializer.loadIndex(
                loadedIndex,
                "index.bin");

        // Confirm the binary save/load path preserves the tree and index structure.
        TreeNode* loadedRoot =
            loadedTree.getRoot();

        bool serializationOk =
            treeSaved &&
            indexSaved &&
            treeLoaded &&
            indexLoaded &&
            loadedRoot != nullptr &&
            loadedTree.countNodes() == tree.countNodes() &&
            loadedTree.countLeaves() == tree.countLeaves() &&
            loadedIndex.getIndex() == index.getIndex();

        if(!serializationOk)
        {
            std::cerr
                << "----------- Serialization round-trip failed -----------"
                << std::endl;
            return 1;
        }
    }

    return 0;
}
