# Vendored SpeexDSP 1.2.1 subset (see VENDORED.md): MDF echo canceller + preprocessor, smallft FFT, float build.
add_library(speexdsp STATIC libspeexdsp/mdf.c libspeexdsp/preprocess.c libspeexdsp/fftwrap.c
  libspeexdsp/smallft.c libspeexdsp/filterbank.c)
target_include_directories(speexdsp SYSTEM PUBLIC include include/speex PRIVATE libspeexdsp)
# smallft FFT (not the bundled KISS FFT: avoids symbol clashes with our kissfft)
target_compile_definitions(speexdsp PRIVATE FLOATING_POINT USE_SMALLFT EXPORT=)
target_compile_options(speexdsp PRIVATE -w)
target_link_libraries(speexdsp PRIVATE m)
