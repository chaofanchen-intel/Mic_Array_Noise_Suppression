# Vendored RNNoise (xiph/rnnoise 70f1d25, BSD-3-Clause; see VENDORED.md): library sources only, generic C (no x86
# runtime dispatch). The model is C source fetched by scripts/fetch_models.py into models/rnnoise/ (not tracked);
# the parent CMakeLists only adds this directory when models/rnnoise/rnnoise_data.c exists.
add_library(rnnoise STATIC src/denoise.c src/rnn.c src/pitch.c src/kiss_fft.c src/celt_lpc.c src/nnet.c
  src/nnet_default.c src/parse_lpcnet_weights.c src/rnnoise_tables.c ${RNNOISE_MODEL_DIR}/rnnoise_data.c)
target_include_directories(rnnoise SYSTEM PUBLIC include PRIVATE src ${RNNOISE_MODEL_DIR})
target_compile_options(rnnoise PRIVATE -w -O3)
target_link_libraries(rnnoise PRIVATE m)
