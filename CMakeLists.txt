# quickai-voice: answers read aloud for QuickAI, with a voice of sherpa-onnx (its prebuilt C library, SHERPA_ONNX_DIR,
# which build/common.sh downloads) and the sound device through miniaudio (src/third_party/miniaudio.h).
cmake_minimum_required(VERSION 3.16)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" QUICKAI_VOICE_VERSION LIMIT_COUNT 1)
project(quickai-voice VERSION ${QUICKAI_VOICE_VERSION} LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
# Windows: the C and C++ runtimes linked in (/MT), as sherpa-onnx's MT builds have them: nothing to install beside it
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")

# sherpa-onnx as its release has it: include/sherpa-onnx/c-api/c-api.h and lib/ (bin/ on Windows has the DLLs too)
set(SHERPA_ONNX_DIR "" CACHE PATH "an unpacked shared release of sherpa-onnx (build/common.sh: fetch_sherpa)")
if (NOT EXISTS "${SHERPA_ONNX_DIR}/include/sherpa-onnx/c-api/c-api.h")
    message(FATAL_ERROR "SHERPA_ONNX_DIR (${SHERPA_ONNX_DIR}) is not an unpacked release of sherpa-onnx")
endif()
add_library(sherpa_onnx_c_api SHARED IMPORTED)
if (ANDROID)
    # sherpa-onnx's Android release: a folder of libraries for each ABI (build/android.sh)
    set(SHERPA_ONNX_LIB "${SHERPA_ONNX_DIR}/jniLibs/${ANDROID_ABI}")
else()
    set(SHERPA_ONNX_LIB "${SHERPA_ONNX_DIR}/lib")
endif()
if (WIN32)
    set_target_properties(sherpa_onnx_c_api PROPERTIES
        IMPORTED_LOCATION "${SHERPA_ONNX_DIR}/lib/sherpa-onnx-c-api.dll"
        IMPORTED_IMPLIB "${SHERPA_ONNX_DIR}/lib/sherpa-onnx-c-api.lib")
elseif (APPLE)
    set_target_properties(sherpa_onnx_c_api PROPERTIES IMPORTED_LOCATION "${SHERPA_ONNX_DIR}/lib/libsherpa-onnx-c-api.dylib")
else()
    set_target_properties(sherpa_onnx_c_api PROPERTIES IMPORTED_LOCATION "${SHERPA_ONNX_LIB}/libsherpa-onnx-c-api.so")
endif()
set_target_properties(sherpa_onnx_c_api PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${SHERPA_ONNX_DIR}/include")

find_package(Threads REQUIRED)

add_executable(quickai-voice src/main.cpp src/miniaudio.c)
target_include_directories(quickai-voice PRIVATE src/third_party)
target_compile_definitions(quickai-voice PRIVATE QUICKAI_VOICE_VERSION="${QUICKAI_VOICE_VERSION}")
target_link_libraries(quickai-voice PRIVATE sherpa_onnx_c_api Threads::Threads ${CMAKE_DL_LIBS})
if (MSVC)
    # onnxruntime's exceptions come through sherpa-onnx's C API (made_or_null): CMake's /EHsc takes it that no extern "C"
    # function throws, and may leave the catch out
    target_compile_options(quickai-voice PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/EHs> $<$<COMPILE_LANGUAGE:CXX>:/EHc->)
endif()
if (APPLE)
    # miniaudio's Core Audio
    target_link_libraries(quickai-voice PRIVATE "-framework CoreFoundation" "-framework CoreAudio" "-framework AudioToolbox")
elseif (UNIX)
    target_link_libraries(quickai-voice PRIVATE m)
    # libsherpa-onnx-c-api.so finds libonnxruntime.so beside itself; the linker is told where that is too
    target_link_options(quickai-voice PRIVATE "-Wl,-rpath-link,${SHERPA_ONNX_LIB}")
endif()
if (ANDROID)
    # Android's libsherpa-onnx-c-api.so has no RUNPATH, and Android's linker looks for a library's libraries only where
    # that library says: the program needs libonnxruntime.so itself, so that it is found beside the program first.
    # miniaudio opens AAudio (libaaudio.so), or OpenSL ES where that fails, when it starts: nothing to link for them.
    target_link_libraries(quickai-voice PRIVATE
        -Wl,--push-state,--no-as-needed "${SHERPA_ONNX_LIB}/libonnxruntime.so" -Wl,--pop-state)
    # CMake gives Android no RPATH (Platform/Android.cmake), but Android's linker reads $ORIGIN (API 24 on), as below
    foreach (_lang C CXX)
        set(CMAKE_EXECUTABLE_RUNTIME_${_lang}_FLAG "-Wl,-rpath,")
        set(CMAKE_EXECUTABLE_RUNTIME_${_lang}_FLAG_SEP ":")
    endforeach()
endif()

# The libraries are beside the program in every package, and found there, and nowhere else (not in the build's folders)
set_target_properties(quickai-voice PROPERTIES BUILD_WITH_INSTALL_RPATH ON)
if (APPLE)
    set_target_properties(quickai-voice PROPERTIES BUILD_RPATH "@loader_path" INSTALL_RPATH "@loader_path")
elseif (UNIX)
    set_target_properties(quickai-voice PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
endif()

install(TARGETS quickai-voice RUNTIME DESTINATION bin)
