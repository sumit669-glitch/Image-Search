# Image Similarity Search

## Overview

Image Similarity Search is an image retrieval system using ORB feature descriptors and a Vocabulary Tree approach.

The system extracts ORB keypoints and descriptors from images, organizes descriptors into a hierarchical vocabulary tree using k-means clustering, and retrieves visually similar images for a given query image.

## Features

* ORB feature extraction
* Vocabulary Tree construction using hierarchical k-means
* Bag-of-Visual-Words image representation
* Similarity-based image retrieval
* Fast visual matching

## Requirements

* C++17
* OpenCV
* CMake
* MSYS2 UCRT64 environment

## Build Instructions

Open PowerShell and make sure the MSYS2 UCRT binaries are available in PATH:

```powershell
$env:PATH='C:\msys64\ucrt64\bin;' + $env:PATH
```

Then configure and build the project:

```powershell
cmake --preset msys2-ucrt
cmake --build --preset msys2-ucrt
```

## Execution Steps

### Default Mode

Run the executable without arguments:

```powershell
.\build-ucrt\ImagesearchCon.exe
```

If no query image is provided, the program automatically selects the first image from the dataset as the query image and retrieves visually similar images.

### Query Image Mode

Run the executable with the dataset folder as the first argument and the query image as the second argument:

```powershell
.\build-ucrt\ImagesearchCon.exe dataset query.jpg
```

You can also use explicit relative paths:

```powershell
.\build-ucrt\ImagesearchCon.exe .\dataset .\query.jpg
```

The program extracts ORB descriptors from the query image, converts them into a Bag-of-Visual-Words representation using the vocabulary tree, and compares them against the indexed image database to return the most similar matches.

## Project Structure

```text
ImageSimilaritySearch/
|
|-- src/
|-- include/
|-- dataset/
|-- build-ucrt/
|-- CMakeLists.txt
|-- CMakePresets.json
|-- README.txt
|-- query.jpg
```

## Notes

* Ensure the dataset path is correctly configured.
* If no query image is supplied, the first dataset image is used automatically.
* Use the format `.\build-ucrt\ImagesearchCon.exe <dataset-folder> <query-image>` when providing custom queries.
