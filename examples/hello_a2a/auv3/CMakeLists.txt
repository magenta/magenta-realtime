set(COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../common")
set(APP_ICON "${COMMON_DIR}/assets/AppIcon.icns")
set_source_files_properties(${APP_ICON} PROPERTIES MACOSX_PACKAGE_LOCATION "Resources")

# The AudioComponent version, as hosts read it: 0xMMMMmmbb. Hosts rescan a
# plugin whose version changed.
string(REPLACE "." ";" AU_VERSION_PARTS "${MAGENTART_VERSION}")
list(GET AU_VERSION_PARTS 0 AU_VERSION_MAJOR)
list(GET AU_VERSION_PARTS 1 AU_VERSION_MINOR)
list(GET AU_VERSION_PARTS 2 AU_VERSION_PATCH)
math(EXPR HELLO_A2A_AU_VERSION "(${AU_VERSION_MAJOR} << 16) | (${AU_VERSION_MINOR} << 8) | ${AU_VERSION_PATCH}")

# ─── AUv3 extension (.appex) ─────────────────────────────────────────────────
# Hello A2A as an audio effect. Links `hello_a2a_core` directly and provides
# `HelloA2aHostAudioIO` (`<HelloA2aAudioIO>`) in place of CoreAudio devices.
add_executable(hello_a2a_au MACOSX_BUNDLE
    HelloA2aAudioUnit.mm
    HelloA2aAUController.mm
    HelloA2aAUParameters.mm
    HelloA2aHostAudioIO.mm
    ${APP_ICON}
)

# Link NSExtensionMain as the entry point (no user-written main())
target_link_options(hello_a2a_au PRIVATE -e _NSExtensionMain)

target_include_directories(hello_a2a_au PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_options(hello_a2a_au PRIVATE -fobjc-arc -Werror=protocol)

target_link_libraries(hello_a2a_au PRIVATE
    hello_a2a_core
    "-framework CoreAudioKit"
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

hello_a2a_resource_copy_commands(HELLO_A2A_AU_RESOURCE_COMMANDS "${APPEX}")

add_custom_target(deploy_mrt3_hello_a2a_au
    DEPENDS hello_a2a_au_app hello_a2a_au
    # Re-embed the appex in the host app (always, not just on re-link)
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_BUNDLE_DIR:hello_a2a_au_app>/Contents/PlugIns"
    COMMAND ${CMAKE_COMMAND} -E remove_directory "${APPEX}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "$<TARGET_BUNDLE_DIR:hello_a2a_au>" "${APPEX}"
    # The app's UI, prompt presets, demo loops and mlx.metallib
    ${HELLO_A2A_AU_RESOURCE_COMMANDS}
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
