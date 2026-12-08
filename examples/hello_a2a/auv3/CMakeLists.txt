set(A2A_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../common")
set(APP_ICON "${COMMON_DIR}/assets/AppIcon.icns")
set_source_files_properties(${APP_ICON} PROPERTIES MACOSX_PACKAGE_LOCATION "Resources")
# The plugin's changes to the app's UI, applied to every page it loads.
set(UI_CHANGES "${CMAKE_CURRENT_SOURCE_DIR}/ui_changes.css")
set_source_files_properties(${UI_CHANGES} PROPERTIES MACOSX_PACKAGE_LOCATION "Resources")

# The AudioComponent version, as hosts read it: 0xMMMMmmbb. Hosts rescan a
# plugin whose version changed.
string(REPLACE "." ";" AU_VERSION_PARTS "${MAGENTART_VERSION}")
list(GET AU_VERSION_PARTS 0 AU_VERSION_MAJOR)
list(GET AU_VERSION_PARTS 1 AU_VERSION_MINOR)
list(GET AU_VERSION_PARTS 2 AU_VERSION_PATCH)
math(EXPR HELLO_A2A_AU_VERSION "(${AU_VERSION_MAJOR} << 16) | (${AU_VERSION_MINOR} << 8) | ${AU_VERSION_PATCH}")

# ─── AUv3 extension (.appex) ─────────────────────────────────────────────────
# Hello A2A as an audio effect. The app's controller, processor, calibration
# and UI build in unchanged; HelloA2aHostAudioIO.mm stands in for
# HelloA2aAudioIO.mm, with the host's track in place of audio devices.
add_executable(hello_a2a_au MACOSX_BUNDLE
    HelloA2aAudioUnit.mm
    HelloA2aAUController.mm
    HelloA2aAUParameters.mm
    HelloA2aHostAudioIO.mm
    ${A2A_DIR}/HelloA2aController.mm
    ${A2A_DIR}/HelloA2aCalibration.mm
    ${A2A_DIR}/HelloA2aExport.mm
    ${A2A_DIR}/HelloA2aProcessor.mm
    ${A2A_DIR}/HelloA2aLiveStyle.cc
    ${A2A_DIR}/calibration/sweep_generator.cc
    ${A2A_DIR}/calibration/matched_filter.cc
    ${A2A_DIR}/calibration/calibration_engine.cc
    ${COMMON_DIR}/cpp/magenta_paths.cpp
    ${COMMON_DIR}/objc/MagentaBaseWebView.mm
    ${COMMON_DIR}/objc/MagentaDevServerProbe.mm
    ${COMMON_DIR}/objc/MagentaWebHostController.mm
    ${COMMON_DIR}/objc/MagentaAudioFile.mm
    ${COMMON_DIR}/objc/MagentaModelDownloader.mm
    ${COMMON_DIR}/objc/MagentaUpdateChecker.mm
    ${COMMON_DIR}/objc/MagentaModelManager.mm
    ${COMMON_DIR}/objc/MagentaOnboarding.mm
    ${COMMON_DIR}/objc/MagentaSettings.mm
    ${APP_ICON}
    ${UI_CHANGES}
)

# Link NSExtensionMain as the entry point (no user-written main())
target_link_options(hello_a2a_au PRIVATE -e _NSExtensionMain)

target_include_directories(hello_a2a_au PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${A2A_DIR}
    ${A2A_DIR}/calibration
    ${COMMON_DIR}/cpp
    ${COMMON_DIR}/objc
)
target_compile_options(hello_a2a_au PRIVATE -fobjc-arc)
# As in the app: the processor still uses manual retain/release.
set_source_files_properties(${A2A_DIR}/HelloA2aProcessor.mm PROPERTIES COMPILE_OPTIONS "-fno-objc-arc")

target_link_libraries(hello_a2a_au PRIVATE
    magentart::core
    "-framework Accelerate"
    "-framework AppKit"
    "-framework AudioToolbox"
    "-framework AVFoundation"
    "-framework CoreAudio"
    "-framework CoreAudioKit"
    "-framework CoreMIDI"
    "-framework WebKit"
    "-framework UniformTypeIdentifiers"
)

set_target_properties(hello_a2a_au PROPERTIES
    MACOSX_BUNDLE TRUE
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist.in"
    MACOSX_BUNDLE_EXECUTABLE_NAME HelloA2A_AU
    MACOSX_BUNDLE_BUNDLE_NAME "HelloA2A_AU"
    MACOSX_BUNDLE_ICON_FILE "AppIcon.icns"
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "com.google.mrt3.hello_a2a.au"
)

# ─── Host app (.app) that carries and registers the extension ────────────────
add_executable(hello_a2a_au_app MACOSX_BUNDLE
    HelloA2aAUHostApp.mm
    ${APP_ICON}
)
target_compile_options(hello_a2a_au_app PRIVATE -fobjc-arc)
target_link_libraries(hello_a2a_au_app PRIVATE "-framework Cocoa")
set_target_properties(hello_a2a_au_app PROPERTIES
    MACOSX_BUNDLE TRUE
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/HostInfo.plist.in"
    MACOSX_BUNDLE_EXECUTABLE_NAME HelloA2A_AUApp
    MACOSX_BUNDLE_BUNDLE_NAME "MRT3 - Hello A2A (AU)"
    MACOSX_BUNDLE_ICON_FILE "AppIcon.icns"
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "com.google.mrt3.hello_a2a.au.host"
)

add_dependencies(hello_a2a_au_app hello_a2a_au)
add_dependencies(hello_a2a_au_app build_hello_a2a_ui)

# ─── Embed, sign, and deploy ─────────────────────────────────────────────────
set(APPEX "$<TARGET_BUNDLE_DIR:hello_a2a_au_app>/Contents/PlugIns/HelloA2A_AU.appex")
set(DEPLOYED_APP "$ENV{HOME}/Applications/MRT3 - Hello A2A (AU).app")

add_custom_target(deploy_mrt3_hello_a2a_au
    DEPENDS hello_a2a_au_app hello_a2a_au
    # Re-embed the appex in the host app (always, not just on re-link)
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_BUNDLE_DIR:hello_a2a_au_app>/Contents/PlugIns"
    COMMAND ${CMAKE_COMMAND} -E remove_directory "${APPEX}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "$<TARGET_BUNDLE_DIR:hello_a2a_au>" "${APPEX}"
    # The app's UI, prompt presets and demo loops, as the app bundles them
    COMMAND ${CMAKE_COMMAND} -E make_directory "${APPEX}/Contents/Resources/ui"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${A2A_DIR}/ui/dist" "${APPEX}/Contents/Resources/ui"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${A2A_DIR}/presets" "${APPEX}/Contents/Resources/presets"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${A2A_DIR}/demo" "${APPEX}/Contents/Resources/demo"
    # Copy mlx.metallib next to the AU binary (MLX runtime resolution: colocated search)
    COMMAND ${CMAKE_COMMAND} -E copy
        "${mlx_BINARY_DIR}/mlx/backend/metal/kernels/mlx.metallib"
        "${APPEX}/Contents/MacOS/mlx.metallib"
    COMMAND sh "${CMAKE_SOURCE_DIR}/examples/scripts/stamp-version.sh"
        "$<TARGET_BUNDLE_DIR:hello_a2a_au_app>/Contents/Info.plist"
        "${APPEX}/Contents/Info.plist"
    # Sign inside-out: nested mlx.metallib, the appex, then the host app.
    COMMAND codesign ${CODESIGN_FLAGS} "${APPEX}/Contents/MacOS/mlx.metallib"
    COMMAND codesign ${CODESIGN_FLAGS}
        --entitlements "${CMAKE_CURRENT_SOURCE_DIR}/Entitlements.plist" --generate-entitlement-der
        "${APPEX}"
    COMMAND codesign ${CODESIGN_FLAGS} "$<TARGET_BUNDLE_DIR:hello_a2a_au_app>"
    # Deploy to ~/Applications
    COMMAND ${CMAKE_COMMAND} -E remove_directory "${DEPLOYED_APP}"
    COMMAND ditto "$<TARGET_BUNDLE_DIR:hello_a2a_au_app>" "${DEPLOYED_APP}"
    # Kill registrar first so it restarts fresh, then register
    COMMAND sh -c "killall -9 AudioComponentRegistrar 2>/dev/null || true"
    COMMAND sleep 1
    COMMAND sh -c "pluginkit -a '${DEPLOYED_APP}/Contents/PlugIns/HelloA2A_AU.appex' 2>/dev/null || true"
    COMMENT "Embedding, signing, and deploying MRT3 - Hello A2A (AU).app"
    VERBATIM
)

# Notarize the deployed MRT3 - Hello A2A (AU).app (requires Developer ID).
magentart_add_notarize_target(notarize_mrt3_hello_a2a_au
    APP "${DEPLOYED_APP}"
    DEPENDS deploy_mrt3_hello_a2a_au
    ZIP_NAME "MRT3_HelloA2A_AU.zip"
    EXTRA_FILES "${CMAKE_CURRENT_SOURCE_DIR}/INSTALL.md"
)
