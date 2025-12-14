cmake_minimum_required(VERSION 3.22)

set(CMAKE_CUDA_ARCHITECTURES "75;86;89")

project(scaler CXX CUDA)

add_executable(scaler
        main.cpp
        jpeg_util.cpp
        jpeg_util.h
        resizer.h
        resizer.cpp
        resizer_cuda.h
        resizer_cuda.cpp
        image.h
        image.cpp
        resizer_sw.h
        resizer_sw.cpp
        cuda_luminance.h
        cuda_luminance.cu
        cuda_resizer_impl_bicubic.h
        cuda_resizer_impl_bicubic.cu
        cuda_resizer_impl_bilinear.h
        cuda_resizer_impl_bilinear.cu
        cuda_resizer_impl_lanczos.h
        cuda_resizer_impl_lanczos.cu
        cuda_resizer_impl.h
        NVidiaMemoryBlock.h
        NVidiaMemoryBlock.cpp
        NVidiaMemoryPool.h
        NVidiaMemoryPool.cpp
)

target_include_directories(scaler
        PRIVATE
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        ./nvidia_headers
)

target_link_libraries(scaler
        PRIVATE
        turbojpeg
        swscale
        cuda
        nvcuvid
)