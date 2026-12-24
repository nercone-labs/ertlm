// Writes, for every ggml type with a to_float, N random blocks and ggml's
// decoding of them: crates/ertlm-quant/tests/data/ggml_dequant.bin.
//
// Format per record: u32 type id, u32 n_blocks, u32 block_bytes,
// u32 n_elements, the blocks' bytes, then f32[n_elements] (little endian).
//
// Build against a ggml checkout (GGML below; the fixture was made at ggml
// commit 3cf03257f219afbe7334045ff7c6a06ac68c627d):
//
//   cmake -S GGML -B ggml-build -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF
//   cmake --build ggml-build --target ggml-base
//   cc -O2 -std=c11 tools/ggml_dequant_reference.c -I GGML/include \
//      ggml-build/src/libggml-base.a -lm -lpthread -lstdc++ -o ggml_dequant_reference
//   ./ggml_dequant_reference crates/ertlm-quant/tests/data/ggml_dequant.bin
//
// (-lc++ instead of -lstdc++ on macOS.) The output is deterministic: rebuilt
// this way it is identical to the committed fixture.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "ggml.h"
static uint64_t s = 0x9E3779B97F4A7C15ull;
static uint8_t rnd(void){ s ^= s<<13; s ^= s>>7; s ^= s<<17; return (uint8_t)(s>>24); }
int main(int argc, char**argv){
  FILE*f=fopen(argv[1],"wb"); const int NB=4;
  for (int t=0;t<GGML_TYPE_COUNT;t++){
    const struct ggml_type_traits* tr=ggml_get_type_traits(t);
    if(!tr->to_float || tr->blck_size==0 || tr->is_quantized==0 && t!=GGML_TYPE_F16 && t!=GGML_TYPE_BF16) continue;
    uint32_t bs=tr->type_size, ne=tr->blck_size*NB; uint8_t buf[4096]; float out[4096];
    for(uint32_t i=0;i<bs*NB;i++) buf[i]=rnd();
    // Keep fp16/bf16 scales finite: clear the top exponent bit of every byte that is the high byte of a scale is too
    // format-specific; instead mask every odd byte so no half has an all-ones exponent.
    if (t!=GGML_TYPE_F16 && t!=GGML_TYPE_BF16) for(uint32_t i=0;i<bs*NB;i++) if((i&1)==1) buf[i]&=0x3F;
    tr->to_float(buf,out,ne);
    uint32_t h[4]={t,NB,bs,ne}; fwrite(h,4,4,f); fwrite(buf,1,bs*NB,f); fwrite(out,4,ne,f);
    printf("%s %u\n", tr->type_name, bs);
  }
  fclose(f); return 0;
}
