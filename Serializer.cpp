// Serializer.cpp: implements binary persistence for the vocabulary tree and index.
#include "Serializer.h"

#include <cstdint>
#include <map>
#include <vector>

namespace
{
// File headers identify artifact type and version before reading binary payloads.
constexpr std::uint32_t TREE_MAGIC = 0x54524545;  // TREE
constexpr std::uint32_t INDEX_MAGIC = 0x49445831; // IDX1
constexpr std::uint32_t SERIAL_VERSION = 1;

// Writes a plain-old-data value in binary form.
template <typename T>
bool writeValue(
    std::ofstream& out,
    const T& value)
{
    out.write(
        reinterpret_cast<const char*>(&value),
        sizeof(T));

    return static_cast<bool>(out);
}

// Reads a plain-old-data value written by writeValue.
template <typename T>
bool readValue(
    std::ifstream& in,
    T& value)
{
    in.read(
        reinterpret_cast<char*>(&value),
        sizeof(T));

    return static_cast<bool>(in);
}
}

// Saves the whole vocabulary tree to a binary file.
bool Serializer::saveTree(
    const VocabularyTree& tree,
    const std::string& filename)
{
    std::ofstream out(
        filename,
        std::ios::binary);

    // File open failure usually means an invalid path or missing write permission.
    if(!out)
    {
        return false;
    }

    return writeValue(out, TREE_MAGIC) &&
           writeValue(out, SERIAL_VERSION) &&
           saveNode(
               out,
               tree.getRoot());
}

// Loads a vocabulary tree from a binary file.
bool Serializer::loadTree(
    VocabularyTree& tree,
    const std::string& filename)
{
    std::ifstream in(
        filename,
        std::ios::binary);

    if(!in)
    {
        return false;
    }

    std::uint32_t magic = 0;
    std::uint32_t version = 0;

    // Validate the file header before trusting the rest of the data.
    if(!readValue(in, magic) ||
       !readValue(in, version) ||
       magic != TREE_MAGIC ||
       version != SERIAL_VERSION)
    {
        return false;
    }

    bool ok = true;
    TreeNode* root =
        loadNode(
            in,
            ok);

    // If loading partially fails, wrap the partial root so its destructor cleans it up.
    if(!ok)
    {
        VocabularyTree cleanup;
        cleanup.setRoot(root);
        return false;
    }

    tree.setRoot(root);
    return true;
}

// Recursively saves one node, its centroid matrix, and its children.
bool Serializer::saveNode(
    std::ofstream& out,
    const TreeNode* node)
{
    // A node marker lets nullptr children or empty roots round-trip safely.
    bool hasNode =
        node != nullptr;

    if(!writeValue(out, hasNode))
    {
        return false;
    }

    if(!hasNode)
    {
        return true;
    }

    int rows =
        node->centroid.rows;

    int cols =
        node->centroid.cols;

    int type =
        node->centroid.type();

    int childCount =
        static_cast<int>(node->children.size());

    if(!writeValue(out, node->nodeId) ||
       !writeValue(out, node->level) ||
       !writeValue(out, node->isLeaf) ||
       !writeValue(out, rows) ||
       !writeValue(out, cols) ||
       !writeValue(out, type))
    {
        return false;
    }

    // Centroids are OpenCV matrices, so write their metadata before raw bytes.
    if(rows > 0 &&
       cols > 0)
    {
        // Binary writing needs continuous memory; clone only when OpenCV storage is strided.
        cv::Mat continuous =
            node->centroid.isContinuous()
                ? node->centroid
                : node->centroid.clone();

        std::size_t dataSize =
            continuous.total() *
            continuous.elemSize();

        out.write(
            reinterpret_cast<const char*>(continuous.ptr()),
            static_cast<std::streamsize>(dataSize));

        if(!out)
        {
            return false;
        }
    }

    if(!writeValue(out, childCount))
    {
        return false;
    }

    // Children are written depth-first so the tree can be reconstructed recursively.
    for(const auto* child : node->children)
    {
        if(!saveNode(out, child))
        {
            return false;
        }
    }

    return true;
}

// Recursively loads one node and reconstructs its subtree.
TreeNode* Serializer::loadNode(
    std::ifstream& in,
    bool& ok)
{
    bool hasNode = false;

    // First read the marker written by saveNode.
    if(!readValue(in, hasNode))
    {
        ok = false;
        return nullptr;
    }

    if(!hasNode)
    {
        return nullptr;
    }

    TreeNode* node =
        new TreeNode();

    // Read the structural fields and centroid metadata.
    int rows = 0;
    int cols = 0;
    int type = 0;
    int childCount = 0;

    if(!readValue(in, node->nodeId) ||
       !readValue(in, node->level) ||
       !readValue(in, node->isLeaf) ||
       !readValue(in, rows) ||
       !readValue(in, cols) ||
       !readValue(in, type))
    {
        ok = false;
        delete node;
        return nullptr;
    }

    // Negative dimensions indicate a corrupt or incompatible file.
    if(rows < 0 ||
       cols < 0)
    {
        ok = false;
        delete node;
        return nullptr;
    }

    // Recreate the centroid matrix and fill it with the saved bytes.
    if(rows > 0 &&
       cols > 0)
    {
        node->centroid.create(
            rows,
            cols,
            type);

        std::size_t dataSize =
            node->centroid.total() *
            node->centroid.elemSize();

        in.read(
            reinterpret_cast<char*>(node->centroid.ptr()),
            static_cast<std::streamsize>(dataSize));

        if(!in)
        {
            ok = false;
            delete node;
            return nullptr;
        }
    }

    // Child count controls how many recursive node reads follow.
    if(!readValue(in, childCount) ||
       childCount < 0)
    {
        ok = false;
        delete node;
        return nullptr;
    }

    node->children.reserve(
        static_cast<std::size_t>(childCount));

    // Load children depth-first in the same order they were saved.
    for(int i = 0;
        i < childCount;
        ++i)
    {
        TreeNode* child =
            loadNode(
                in,
                ok);

        // On failure, give the partial subtree to VocabularyTree for cleanup.
        if(!ok)
        {
            VocabularyTree cleanup;
            cleanup.setRoot(node);
            return nullptr;
        }

        node->children.push_back(child);
    }

    return node;
}

// Saves the visual-word inverted index to a binary file.
bool Serializer::saveIndex(
    const InvertedIndex& index,
    const std::string& filename)
{
    std::ofstream out(
        filename,
        std::ios::binary);

    if(!out)
    {
        return false;
    }

    // Index format: magic/version, number of words, then each word's image list.
    const auto& data =
        index.getIndex();

    int size =
        static_cast<int>(data.size());

    if(!writeValue(out, INDEX_MAGIC) ||
       !writeValue(out, SERIAL_VERSION) ||
       !writeValue(out, size))
    {
        return false;
    }

    // Write each visual word and all image IDs that contain it.
    for(const auto& entry : data)
    {
        int wordId =
            entry.first;

        int vecSize =
            static_cast<int>(entry.second.size());

        if(!writeValue(out, wordId) ||
           !writeValue(out, vecSize))
        {
            return false;
        }

        for(int imageId : entry.second)
        {
            if(!writeValue(out, imageId))
            {
                return false;
            }
        }
    }

    return true;
}

// Loads the visual-word inverted index from a binary file.
bool Serializer::loadIndex(
    InvertedIndex& index,
    const std::string& filename)
{
    std::ifstream in(
        filename,
        std::ios::binary);

    if(!in)
    {
        return false;
    }

    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    int size = 0;

    // Validate header and size before allocating vectors from file data.
    if(!readValue(in, magic) ||
       !readValue(in, version) ||
       !readValue(in, size) ||
       magic != INDEX_MAGIC ||
       version != SERIAL_VERSION ||
       size < 0)
    {
        return false;
    }

    std::map<int, std::vector<int>> data;

    // Rebuild the map one visual word at a time.
    for(int i = 0;
        i < size;
        ++i)
    {
        int wordId = 0;
        int vecSize = 0;

        if(!readValue(in, wordId) ||
           !readValue(in, vecSize) ||
           vecSize < 0)
        {
            return false;
        }

        // Allocate the posting list for this visual word.
        std::vector<int> images(
            static_cast<std::size_t>(vecSize));

        for(int j = 0;
            j < vecSize;
            ++j)
        {
            if(!readValue(in, images[j]))
            {
                return false;
            }
        }

        data[wordId] =
            std::move(images);
    }

    // Replace the caller's index only after the full file has loaded successfully.
    index.setIndex(data);
    return true;
}
