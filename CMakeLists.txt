cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(llm_asm_zephyr_arm64)

target_sources(app PRIVATE
  src/hvf_boot.c
  src/kernels_arm64.S
  src/sme_arm64.S
  src/tp_zephyr.c
  src/tokenizer.c
  src/transformer.c
  src/main.c
)

target_compile_options(app PRIVATE -O3)

# Override z_arm64_el_highest_init so macOS HVF does not trap on write_cntfrq_el0.
zephyr_ld_options(-Wl,--wrap=z_arm64_el_highest_init)
