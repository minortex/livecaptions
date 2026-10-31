cmake_minimum_required(VERSION 3.21)
project(paraformer_caption LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Qt6 6.5 REQUIRED COMPONENTS Quick DBus)
qt_standard_project_setup(REQUIRES 6.5)

set(SHERPA_ONNX_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/sherpa-onnx)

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
set_target_properties(paraformer-caption PROPERTIES
    BUILD_RPATH ${SHERPA_ONNX_DIR}/lib
)
