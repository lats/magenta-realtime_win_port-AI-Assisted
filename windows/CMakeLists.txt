cmake_minimum_required(VERSION 3.27)
project(MagentaRTWindows VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(MRT_BUILD_HOST "Build JUCE standalone and VST3" ON)
set(MRT_JUCE_PATH "" CACHE PATH "Optional local JUCE checkout")

find_package(Threads REQUIRED)
add_library(mrt_portable STATIC
    src/RealtimeBridge.cpp
    ../core/src/midi_note_tracker.cpp)
target_include_directories(mrt_portable PUBLIC
    src ../core/include ../core/src)
target_link_libraries(mrt_portable PUBLIC Threads::Threads)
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
    target_sources(MRTWindows PRIVATE src/Plugin.cpp src/SocketBackend.cpp)
    # Replace JUCE's default AppData settings location with an explicit D: path.
    target_sources(MRTWindows_Standalone PRIVATE src/StandaloneApp.cpp)
    target_compile_definitions(MRTWindows_Standalone PRIVATE JUCE_USE_CUSTOM_PLUGIN_STANDALONE_APP=1)
    target_compile_definitions(MRTWindows PRIVATE
        JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
    target_link_libraries(MRTWindows PRIVATE
        mrt_portable
        juce::juce_audio_utils
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)
endif()
