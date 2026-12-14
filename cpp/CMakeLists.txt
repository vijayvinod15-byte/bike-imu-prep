cmake_minimum_required(VERSION 3.16)
project(bikeimu_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(bikeimu src/main.cpp)

enable_testing()

add_executable(test_highpass tests/test_highpass.cpp)
target_include_directories(test_highpass PRIVATE src)
add_test(NAME highpass COMMAND test_highpass)

add_executable(test_resampler tests/test_resampler.cpp)
target_include_directories(test_resampler PRIVATE src)
add_test(NAME resampler COMMAND test_resampler)

add_executable(test_alignment tests/test_alignment.cpp)
target_include_directories(test_alignment PRIVATE src)
add_test(NAME alignment COMMAND test_alignment)

add_executable(test_travel tests/test_travel.cpp)
target_include_directories(test_travel PRIVATE src)
add_test(NAME travel COMMAND test_travel)