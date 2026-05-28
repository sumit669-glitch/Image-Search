cmake_minimum_required(VERSION 3.5)

project(ImagesearchCon LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OpenCV_DIR "C:/msys64/ucrt64/lib/cmake/opencv4")
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs features2d)

file(TO_CMAKE_PATH "${CMAKE_CXX_COMPILER}" NORMALIZED_CXX_COMPILER)
if(OpenCV_DIR MATCHES "msys64/ucrt64" AND NOT NORMALIZED_CXX_COMPILER MATCHES "msys64/ucrt64")
    message(FATAL_ERROR
        "This project is using MSYS2 UCRT OpenCV, so it must be built with "
        "the MSYS2 UCRT compiler at C:/msys64/ucrt64/bin/g++.exe. "
        "The current compiler is: ${CMAKE_CXX_COMPILER}")
endif()

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include dirs: ${OpenCV_INCLUDE_DIRS}")

add_executable(ImagesearchCon
    src/main.cpp
    src/ImageLoader.cpp
    src/DescriptorExtractor.cpp
    src/VocabularyTree.cpp
    src/InvertedIndex.cpp
    src/TFIDF.cpp
    src/ImageSearcher.cpp
    src/Serializer.cpp
    include/Types.h
    include/ImageLoader.h
    include/DescriptorExtractor.h
    include/VocabularyTree.h
    include/InvertedIndex.h
    include/TFIDF.h
    include/ImageSearcher.h
    include/Serializer.h
)

target_include_directories(ImagesearchCon PRIVATE
    include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(ImagesearchCon
    ${OpenCV_LIBS}
)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
    target_link_libraries(ImagesearchCon stdc++fs)
endif()
