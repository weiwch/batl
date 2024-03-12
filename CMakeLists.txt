cmake_minimum_required(VERSION 3.22.1 FATAL_ERROR)

project(main_app)
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
SET(MKL_INTERFACE_FULL intel_lp64)
if(MKL_FOUND)
    find_package(MKL REQUIRED)
    message("-------- MKL OK -------- ")
endif()
find_package(OpenMP REQUIRED)
message("-------- OpenMP  OK -------- ")


SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -mavx2 -mfma -ffp-contract=fast -ffast-math")
message("!! : CMAKE_CXX_FLAGS now is ${CMAKE_CXX_FLAGS}")

if(COMPLIE_FILTER)
    find_package(SWIG REQUIRED COMPONENTS python)
    message("SWIG found: ${SWIG_EXECUTABLE}")
    if(SWIG_FOUND)
        include(${SWIG_USE_FILE})
        set(UseSWIG_TARGET_NAME_PREFERENCE STANDARD)
        set_property(SOURCE batl_filter.i PROPERTY CPLUSPLUS ON)
        
        FIND_PACKAGE(Python3 REQUIRED COMPONENTS Interpreter Development NumPy)
        message("!! use python: ${Python3_INCLUDE_DIRS}" "${Python3_NumPy_INCLUDE_DIRS}")

        include_directories(${Python3_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR} ${Python3_NumPy_INCLUDE_DIRS})
        set(SWIG_USE_TARGET_INCLUDE_DIRECTORIES TRUE)
        SWIG_ADD_LIBRARY(batl_filter TYPE SHARED LANGUAGE python SOURCES batl_filter.i batl_utils.cpp batl_filter.cpp batl_filter_wrap.cpp)

        if(MKL_FOUND)
            target_link_libraries(batl_filter PUBLIC MKL::MKL OpenMP::OpenMP_CXX "iomp5") 
        else()
            target_link_libraries(batl_filter PUBLIC OpenMP::OpenMP_CXX "gomp") 
        endif()
    endif()
    return()
endif()


find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
message("!! : CMAKE_CXX_FLAGS now is ${CMAKE_CXX_FLAGS}")
set(LIBSRCS IndexBATL.cpp batl_utils.cpp batl_filter.cpp)
ADD_LIBRARY(batl SHARED ${LIBSRCS})
# SWIG_LINK_LIBRARIES(example ${PYTHON_LIBRARIES})
# find_package(PythonLibs REQUIRED)
# include_directories(${PYTHON_INCLUDE_DIRS} "/home/wwq/ANN/batl" ${TORCH_INCLUDE_DIRS} )
# set(SWIG_USE_TARGET_INCLUDE_DIRECTORIES TRUE)
# swig_add_library(batl_filter TYPE SHARED LANGUAGE python SOURCES batl_filter.i)
# set_source_files_properties(SWIG_USE_LIBRARY_INCLUDE_DIRECTORIES TRUE)

target_link_libraries(batl PUBLIC "${TORCH_LIBRARIES}" MKL::MKL OpenMP::OpenMP_CXX "iomp5") 
message("!! : TORCH_LIBRARIES now is ${TORCH_LIBRARIES}")# #ifdef USE_FAISS
add_executable(main_app main.cpp)
target_link_libraries(main_app batl)