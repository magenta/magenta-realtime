# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Hello A2A standalone macOS app (audio-to-audio).
# Models and resources are loaded from ~/Documents/Magenta/magenta-rt-v3/
# at runtime — see examples/common/cpp/magenta_paths.h.

set(APP_ICON "${CMAKE_CURRENT_SOURCE_DIR}/../common/assets/AppIcon.icns")
set_source_files_properties(${APP_ICON} PROPERTIES MACOSX_PACKAGE_LOCATION "Resources")

# ─── Shared native core (compiled once, linked by standalone app and AUv3) ───
add_library(hello_a2a_core OBJECT
    HelloA2aController.mm
    HelloA2aCalibration.mm
    HelloA2aExport.mm
    HelloA2aProcessor.mm
    HelloA2aLiveStyle.cc
    calibration/sweep_generator.cc
    calibration/matched_filter.cc
    calibration/calibration_engine.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/cpp/magenta_paths.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc/MagentaBaseWebView.mm
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc/MagentaDevServerProbe.mm
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc/MagentaWebHostController.mm
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc/MagentaAudioFile.mm
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc/MagentaModelDownloader.mm
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc/MagentaUpdateChecker.mm
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc/MagentaModelManager.mm
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc/MagentaOnboarding.mm
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc/MagentaSettings.mm
)

target_include_directories(hello_a2a_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/calibration
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/objc
)
target_compile_options(hello_a2a_core PRIVATE -fobjc-arc)
# The processor is researcher-owned and still uses manual retain/release.
set_source_files_properties(HelloA2aProcessor.mm PROPERTIES COMPILE_OPTIONS "-fno-objc-arc")

target_link_libraries(hello_a2a_core PUBLIC
    magentart::core
    "-framework Accelerate"
    "-framework AppKit"
    "-framework AudioToolbox"
    "-framework AVFoundation"
    "-framework CoreAudio"
    "-framework CoreMIDI"
    "-framework WebKit"
    "-framework UniformTypeIdentifiers"
)

# Emits COMMAND arguments that bundle the shared UI, presets, demo loops and
# MLX metallib into `BUNDLE_DIR` (used by both the standalone app and AUv3).
function(hello_a2a_resource_copy_commands OUT_VAR BUNDLE_DIR)
    set(a2a_dir "${CMAKE_SOURCE_DIR}/examples/hello_a2a")
    set(${OUT_VAR}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${BUNDLE_DIR}/Contents/Resources/ui"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${a2a_dir}/ui/dist" "${BUNDLE_DIR}/Contents/Resources/ui"
        COMMAND ${CMAKE_COMMAND} -E remove_directory "${BUNDLE_DIR}/Contents/Resources/prompts"
        COMMAND ${CMAKE_COMMAND} -E remove_directory "${BUNDLE_DIR}/Contents/Resources/presets"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${a2a_dir}/presets" "${BUNDLE_DIR}/Contents/Resources/presets"
        COMMAND ${CMAKE_COMMAND} -E remove_directory "${BUNDLE_DIR}/Contents/Resources/demo"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${a2a_dir}/demo" "${BUNDLE_DIR}/Contents/Resources/demo"
        COMMAND ${CMAKE_COMMAND} -E copy
            "${mlx_BINARY_DIR}/mlx/backend/metal/kernels/mlx.metallib"
            "${BUNDLE_DIR}/Contents/MacOS/mlx.metallib"
        PARENT_SCOPE
    )
endfunction()

add_executable(hello_a2a MACOSX_BUNDLE
    HelloA2a.mm
    HelloA2aAudioIO.mm
    ${APP_ICON}
)

target_compile_options(hello_a2a PRIVATE -fobjc-arc -Werror=protocol)

target_link_libraries(hello_a2a PRIVATE
    hello_a2a_core
    absl::flags
    absl::flags_parse
)

set_target_properties(hello_a2a PROPERTIES
    MACOSX_BUNDLE TRUE
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/HelloA2aInfo.plist.in"
    MACOSX_BUNDLE_EXECUTABLE_NAME hello_a2a
    MACOSX_BUNDLE_BUNDLE_NAME "MRT3 - Hello A2A"
    MACOSX_BUNDLE_ICON_FILE "AppIcon.icns"
    MACOSX_BUNDLE_GUI_IDENTIFIER "com.google.mrt3.hello_a2a"
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "com.google.mrt3.hello_a2a"
)

add_executable(a2a_calibration_test
    calibration/calibration_test.cc
    calibration/sweep_generator.cc
    calibration/matched_filter.cc
)
target_include_directories(a2a_calibration_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/calibration)
target_link_libraries(a2a_calibration_test PRIVATE "-framework Accelerate")

# Headless live style pipeline check; needs the MusicCoCa assets:
#   a2a_live_style_test <resources_dir> <audio.wav> [prompt tokens...]
add_executable(a2a_live_style_test
    live_style_test.cc
    HelloA2aLiveStyle.cc
)
target_link_libraries(a2a_live_style_test PRIVATE magentart::core)

# ─── Hello A2A React UI Build Target ─────────────────────────────────────────
add_custom_target(build_hello_a2a_ui ALL
    COMMAND npm run build
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/ui
    COMMENT "Building Hello A2A UI..."
)
add_dependencies(build_hello_a2a_ui npm_install_root)
add_dependencies(hello_a2a build_hello_a2a_ui)

# ─── Deploy standalone app ───────────────────────────────────────────────────
hello_a2a_resource_copy_commands(HELLO_A2A_RESOURCE_COMMANDS "$<TARGET_BUNDLE_DIR:hello_a2a>")

add_custom_target(deploy_mrt3_hello_a2a
    DEPENDS hello_a2a
    ${HELLO_A2A_RESOURCE_COMMANDS}
    COMMAND sh "${CMAKE_SOURCE_DIR}/examples/scripts/stamp-version.sh"
        "$<TARGET_BUNDLE_DIR:hello_a2a>/Contents/Info.plist"
    # Sign inside-out: nested mlx.metallib first, then the outer bundle.
    COMMAND codesign ${CODESIGN_FLAGS}
        "$<TARGET_BUNDLE_DIR:hello_a2a>/Contents/MacOS/mlx.metallib"
    COMMAND codesign ${CODESIGN_FLAGS}
        --entitlements "${CMAKE_CURRENT_SOURCE_DIR}/HelloA2aEntitlements.plist"
        --generate-entitlement-der
        "$<TARGET_BUNDLE_DIR:hello_a2a>"
    # Deploy to ~/Applications
    COMMAND ${CMAKE_COMMAND} -E remove_directory
        "$ENV{HOME}/Applications/MRT3 - Hello A2A.app"
    COMMAND ditto
        "$<TARGET_BUNDLE_DIR:hello_a2a>"
        "$ENV{HOME}/Applications/MRT3 - Hello A2A.app"
    COMMENT "Building and deploying MRT3 - Hello A2A standalone app"
    VERBATIM
)

# Notarize the deployed MRT3 - Hello A2A.app (requires Developer ID).
magentart_add_notarize_target(notarize_mrt3_hello_a2a
    APP "$ENV{HOME}/Applications/MRT3 - Hello A2A.app"
    DEPENDS deploy_mrt3_hello_a2a
    ZIP_NAME "HelloA2A.zip"
)
