cmake_minimum_required(VERSION 3.16)
project(panda_trajectory_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(panda_toppra src/toppra.cpp)
target_include_directories(panda_toppra PUBLIC include)
target_compile_options(panda_toppra PRIVATE -Wall -Wextra -Wpedantic)

add_executable(toppra_bench src/toppra_bench.cpp)
target_link_libraries(toppra_bench PRIVATE panda_toppra)

add_library(panda_rrt_connect src/rrt_connect.cpp)
target_include_directories(panda_rrt_connect PUBLIC include)
target_compile_options(panda_rrt_connect PRIVATE -Wall -Wextra -Wpedantic)

add_executable(rrt_connect_bench src/rrt_connect_bench.cpp)
target_link_libraries(rrt_connect_bench PRIVATE panda_rrt_connect)
target_compile_options(rrt_connect_bench PRIVATE -Wall -Wextra -Wpedantic)

add_executable(rrt_connect_random_batch src/rrt_connect_random_batch.cpp)
target_link_libraries(rrt_connect_random_batch PRIVATE panda_rrt_connect)
target_compile_options(rrt_connect_random_batch PRIVATE -Wall -Wextra -Wpedantic)

find_package(ompl QUIET)
if(ompl_FOUND)
  find_library(OMPL_SHARED_LIBRARY NAMES ompl REQUIRED)
  add_executable(ompl_rrt_bench src/ompl_rrt_bench.cpp)
  target_include_directories(ompl_rrt_bench PRIVATE ${OMPL_INCLUDE_DIRS})
  # Link the shared OMPL library directly. Some distributions omit the
  # unversioned Boost development symlinks listed by omplConfig.cmake even
  # though OMPL's own runtime dependencies are installed and resolvable.
  target_link_libraries(ompl_rrt_bench PRIVATE ${OMPL_SHARED_LIBRARY})
  target_compile_options(ompl_rrt_bench PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(ompl_rrt_random_batch src/ompl_rrt_random_batch.cpp)
  target_include_directories(ompl_rrt_random_batch PRIVATE ${OMPL_INCLUDE_DIRS})
  target_link_libraries(ompl_rrt_random_batch PRIVATE ${OMPL_SHARED_LIBRARY})
  target_compile_options(ompl_rrt_random_batch PRIVATE -Wall -Wextra -Wpedantic)
  message(STATUS "OMPL found: enabling ompl_rrt_bench")
else()
  message(STATUS "OMPL not found: ompl_rrt_bench will not be built")
endif()
