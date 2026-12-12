cmake_minimum_required(VERSION 3.16)
project(bikeimu_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(bikeimu src/main.cpp)

enable_testing()

add_executable(test_highpass tests/test_highpass.cpp)
target_include_directories(test_highpass PRIVATE src)
add_test(NAME highpass COMMAND test_highpass)