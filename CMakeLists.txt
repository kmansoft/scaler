cmake_minimum_required(VERSION 3.22)

project(scalertest CXX CUDA)

add_executable(scalertest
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
		cuda_resizer_bicubic_impl.h
		cuda_resizer_bicubic_impl.cu
		cuda_resizer_bilinear_impl.h
		cuda_resizer_bilinear_impl.cu
		cuda_resizer_impl.h
		NVidiaMemoryBlock.h
		NVidiaMemoryBlock.cpp
		NVidiaMemoryPool.h
		NVidiaMemoryPool.cpp
)

target_include_directories(scalertest
		PRIVATE
		./nvidia_headers
)

target_link_libraries(scalertest
		PRIVATE
		turbojpeg
		swscale
		cuda
		nvcuvid
)