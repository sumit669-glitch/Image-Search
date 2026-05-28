// Serializer.h: declares binary save/load helpers for trained artifacts.
#pragma once

#include <fstream>
#include <string>

#include "InvertedIndex.h"
#include "VocabularyTree.h"

// Saves and loads the vocabulary tree and inverted index as binary files.
class Serializer
{
public:
    // Writes the trained vocabulary tree to disk.
    bool saveTree(
        const VocabularyTree& tree,
        const std::string& filename);

    // Reads a vocabulary tree from disk and installs it into the given object.
    bool loadTree(
        VocabularyTree& tree,
        const std::string& filename);

    // Writes the visual-word inverted index to disk.
    bool saveIndex(
        const InvertedIndex& index,
        const std::string& filename);

    // Reads the visual-word inverted index from disk.
    bool loadIndex(
        InvertedIndex& index,
        const std::string& filename);

private:
    // Recursively writes one tree node and all children.
    bool saveNode(
        std::ofstream& out,
        const TreeNode* node);

    // Recursively reads one tree node and all children.
    TreeNode* loadNode(
        std::ifstream& in,
        bool& ok);
};
