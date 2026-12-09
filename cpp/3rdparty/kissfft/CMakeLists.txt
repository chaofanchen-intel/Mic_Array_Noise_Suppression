# Vendored KISS FFT 131.1.0 (see VENDORED.md): complex + real FFT, float.
add_library(kissfft STATIC kiss_fft.c kiss_fftr.c)
target_include_directories(kissfft SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(kissfft PUBLIC kiss_fft_scalar=float)
target_compile_options(kissfft PRIVATE -w)
target_link_libraries(kissfft PRIVATE m)
add_library(kissfft::kissfft ALIAS kissfft)
