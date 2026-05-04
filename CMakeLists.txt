cmake_minimum_required(VERSION 3.15)
project(recombinhunt VERSION 7.0.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)


# Опции сборки
option(BUILD_VALIDATION "Build with validation dump support" OFF)
option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(USE_MKL "Use Intel MKL for Eigen" OFF)


# MSYS2 MINGW64 специфичные настройки
if(MINGW)
    message(STATUS "Building for MSYS2 MINGW64")
    
    # Пути для MSYS2 (пакеты установлены через pacman)
    set(CMAKE_PREFIX_PATH "${CMAKE_PREFIX_PATH};/mingw64")
    
    # Дополнительные флаги для MINGW
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wa,-mbig-obj")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -static-libgcc -static-libstdc++")
    
    # Отключаем предупреждения о неиспользуемых аргументах
    add_compile_options(-Wno-unused-parameter)
endif()


# Поиск зависимостей


# Eigen3
find_package(Eigen3 REQUIRED)
if(NOT Eigen3_FOUND)
    message(FATAL_ERROR "Eigen3 not found. Install with: pacman -S mingw-w64-x86_64-eigen3")
endif()

# Arrow (Parquet)
find_package(Arrow REQUIRED)
find_package(Parquet REQUIRED)
if(NOT Arrow_FOUND OR NOT Parquet_FOUND)
    message(FATAL_ERROR "Arrow/Parquet not found. Install with: pacman -S mingw-w64-x86_64-apache-arrow")
endif()

# nlohmann_json
find_package(nlohmann_json REQUIRED)
if(NOT nlohmann_json_FOUND)
    message(FATAL_ERROR "nlohmann_json not found. Install with: pacman -S mingw-w64-x86_64-nlohmann-json")
endif()


# Исходные файлы
set(RECOMBINHUNT_SOURCES
    src/environment.cpp
    src/experiment.cpp
    src/genome_view.cpp
    src/region.cpp
    src/utils.cpp
    src/data_loader.cpp
)

set(RECOMBINHUNT_HEADERS
    include/recombinhunt/environment.hpp
    include/recombinhunt/experiment.hpp
    include/recombinhunt/genome_view.hpp
    include/recombinhunt/region.hpp
    include/recombinhunt/types.hpp
    include/recombinhunt/utils.hpp
    include/recombinhunt/data_loader.hpp
)

# Добавляем дамп для валидации
if(BUILD_VALIDATION)
    list(APPEND RECOMBINHUNT_SOURCES src/experiment_dump.cpp)
endif()


# Библиотека
add_library(recombinhunt SHARED ${RECOMBINHUNT_SOURCES})

target_include_directories(recombinhunt
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(recombinhunt
    PUBLIC
        Eigen3::Eigen
        Arrow::arrow_shared
        Parquet::parquet_shared
        nlohmann_json::nlohmann_json
)

# Определения для валидации
if(BUILD_VALIDATION)
    target_compile_definitions(recombinhunt PRIVATE DEBUG_VALIDATION)
endif()

# Свойства для MSYS2
set_target_properties(recombinhunt PROPERTIES
    PREFIX "lib"
    IMPORT_PREFIX "lib"
    OUTPUT_NAME "recombinhunt"
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

if(MINGW)
    target_link_options(recombinhunt PRIVATE -Wl,--export-all-symbols)
endif()


# Тестовый пример
if(BUILD_VALIDATION)
    add_executable(run_validation examples/run_validation.cpp)
    target_link_libraries(run_validation recombinhunt)
endif()


# Установка
install(TARGETS recombinhunt
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY include/recombinhunt DESTINATION include)