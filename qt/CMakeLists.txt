set(SHERPA_ONNX_DIR ${PROJECT_SOURCE_DIR}/third_party/sherpa-onnx CACHE PATH
    "sherpa-onnx root holding include/ and lib/ (override when packaging)")

if(NOT EXISTS ${SHERPA_ONNX_DIR}/lib/libsherpa-onnx-c-api.so)
    message(FATAL_ERROR
        "sherpa-onnx C API libraries are missing.\n"
        "Run: ${PROJECT_SOURCE_DIR}/scripts/fetch_sherpa_onnx.sh")
endif()

# Kirigami is used for theme colours/fonts; linking it also lets Qt know about
# the QML plugins behind `import org.kde.kirigami`.
find_package(KF6Kirigami QUIET)

qt_add_executable(paraformer-caption main.cpp asr_engine.cpp)
qt_add_qml_module(paraformer-caption
    URI Caption
    VERSION 1.0
    QML_FILES Main.qml
)
qt_add_resources(paraformer-caption "controls_style"
    PREFIX "/"
    FILES qtquickcontrols2.conf
)
target_include_directories(paraformer-caption PRIVATE ${SHERPA_ONNX_DIR}/include)
target_link_libraries(paraformer-caption PRIVATE
    Qt6::Quick Qt6::DBus
    ${SHERPA_ONNX_DIR}/lib/libsherpa-onnx-c-api.so
)
if(TARGET KF6::Kirigami)
    target_link_libraries(paraformer-caption PRIVATE KF6::Kirigami)
endif()
set_target_properties(paraformer-caption PROPERTIES
    BUILD_RPATH ${SHERPA_ONNX_DIR}/lib
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)
