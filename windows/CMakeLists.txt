cmake_minimum_required(VERSION 3.27)
project(MagentaRTWindows VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(MRT_BUILD_HOST "Build JUCE standalone and VST3" ON)
set(MRT_JUCE_PATH "" CACHE PATH "Optional local JUCE checkout")

# Only the standalone floating-point resampler from SpeexDSP is needed.
# Use a project-specific symbol prefix and no system Speex installation.
set(MRT_SPEEX_PATH "" CACHE PATH "Optional local SpeexDSP 1.2.1 source checkout")
if(MRT_SPEEX_PATH)
    set(mrt_speex_SOURCE_DIR "${MRT_SPEEX_PATH}")
else()
    include(FetchContent)
    FetchContent_Declare(mrt_speex
        GIT_REPOSITORY https://github.com/xiph/speexdsp.git
        GIT_TAG 1b28a0f61bc31162979e1f26f3981fc3637095c8
        SOURCE_SUBDIR no-cmake-project)
    FetchContent_MakeAvailable(mrt_speex)
endif()
add_library(mrt_speexdsp STATIC "${mrt_speex_SOURCE_DIR}/libspeexdsp/resample.c")
target_include_directories(mrt_speexdsp PUBLIC "${mrt_speex_SOURCE_DIR}/include/speex"
    PRIVATE "${mrt_speex_SOURCE_DIR}/libspeexdsp")
target_compile_definitions(mrt_speexdsp PUBLIC OUTSIDE_SPEEX RANDOM_PREFIX=mrtwin_speex
    PRIVATE FLOATING_POINT)
set_target_properties(mrt_speexdsp PROPERTIES POSITION_INDEPENDENT_CODE ON C_STANDARD 11 C_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
add_library(mrt_portable STATIC
    src/RealtimeBridge.cpp
    src/RateConverter.cpp
    ../core/src/midi_note_tracker.cpp)
target_include_directories(mrt_portable PUBLIC
    src ../core/include ../core/src)
target_link_libraries(mrt_portable PUBLIC Threads::Threads PRIVATE mrt_speexdsp)
set_target_properties(mrt_portable PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mrt_portable PRIVATE /W4 /utf-8)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(mrt_core_tests tests/core_tests.cpp)
    target_link_libraries(mrt_core_tests PRIVATE mrt_portable)
    add_test(NAME mrt_core_tests COMMAND mrt_core_tests)
endif()

if(MRT_BUILD_HOST)
    if(NOT WIN32)
        message(FATAL_ERROR "JUCE host currently targets Windows. Use -DMRT_BUILD_HOST=OFF to test the portable core.")
    endif()
    if(MRT_JUCE_PATH)
        add_subdirectory("${MRT_JUCE_PATH}" "${CMAKE_CURRENT_BINARY_DIR}/JUCE")
    else()
        include(FetchContent)
        FetchContent_Declare(juce
            GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
            GIT_TAG 3af3ce009f6a02f6fa651008fffb5b41743a9fab)
        FetchContent_MakeAvailable(juce)
    endif()

    juce_add_plugin(MRTWindows
        COMPANY_NAME "MRT Windows Port"
        PRODUCT_NAME "Magenta RealTime Windows"
        PLUGIN_MANUFACTURER_CODE MrWp
        PLUGIN_CODE MrtW
        IS_SYNTH FALSE
        NEEDS_MIDI_INPUT TRUE
        NEEDS_MIDI_OUTPUT FALSE
        IS_MIDI_EFFECT FALSE
        COPY_PLUGIN_AFTER_BUILD FALSE
        VST3_CATEGORIES Fx
        FORMATS Standalone VST3)
    # Use the same storage layout as storage.py, compiled into the host.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/storage-layout.json")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/storage-layout.json" MRT_STORAGE_LAYOUT_JSON)
    string(JSON MRT_STORAGE_COUNT LENGTH "${MRT_STORAGE_LAYOUT_JSON}")
    math(EXPR MRT_STORAGE_LAST "${MRT_STORAGE_COUNT} - 1")
    set(MRT_STORAGE_LAYOUT_CPP "")
    foreach(i RANGE ${MRT_STORAGE_LAST})
        string(JSON name MEMBER "${MRT_STORAGE_LAYOUT_JSON}" ${i})
        string(JSON relative GET "${MRT_STORAGE_LAYOUT_JSON}" "${name}")
        string(APPEND MRT_STORAGE_LAYOUT_CPP "    {L\"${name}\", L\"${relative}\"},\n")
    endforeach()
    configure_file(src/StorageDefaults.h.in "${CMAKE_CURRENT_BINARY_DIR}/generated/StorageDefaults.h" @ONLY)
    target_sources(MRTWindows PRIVATE src/Plugin.cpp src/SocketBackend.cpp src/WorkerProcess.cpp src/StoragePaths.cpp)
    target_include_directories(MRTWindows PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    # Replace JUCE's default AppData settings location with an explicit D: path.
    target_sources(MRTWindows_Standalone PRIVATE src/StandaloneApp.cpp)
    if(MSVC)
        target_compile_options(MRTWindows PRIVATE /utf-8)
        target_compile_options(MRTWindows_Standalone PRIVATE /utf-8)
    endif()
    target_compile_definitions(MRTWindows_Standalone PRIVATE JUCE_USE_CUSTOM_PLUGIN_STANDALONE_APP=1)
    target_compile_definitions(MRTWindows PRIVATE
        JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
    target_link_libraries(MRTWindows PRIVATE
        mrt_portable
        juce::juce_audio_utils
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)
    if(BUILD_TESTING)
        add_executable(mrt_host_tests tests/host_tests.cpp)
        target_link_libraries(mrt_host_tests PRIVATE MRTWindows juce::juce_audio_utils)
        target_compile_definitions(mrt_host_tests PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
        add_test(NAME mrt_host_tests COMMAND mrt_host_tests)
    endif()
    foreach(wrapper MRTWindows_Standalone MRTWindows_VST3)
        add_custom_command(TARGET ${wrapper} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/third_party/speexdsp-COPYING.txt"
                "$<TARGET_FILE_DIR:${wrapper}>/speexdsp-COPYING.txt")
    endforeach()
endif()
