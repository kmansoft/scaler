cmake_minimum_required(VERSION 3.22)

project(scalertest)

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
)

target_link_libraries(scalertest PRIVATE
		turbojpeg
		swscale
)