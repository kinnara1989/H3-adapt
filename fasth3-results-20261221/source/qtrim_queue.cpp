#include "torch_npu/csrc/framework/OpCommand.h"
extern "C" void launch(void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*);
extern "C" int enqueue(void *stream,uint8_t *q,uint8_t *k,uint8_t *v,uint8_t *order,uint8_t *rows,
                       uint8_t *o,uint8_t *ws,uint8_t *lse,uint8_t *tiling,uint8_t *route) {
    try {
        at_npu::native::OpCommand::RunOpApiV2("H3QTrim", [=]() -> int {
            launch(stream,q,k,v,order,rows,o,ws,lse,tiling,route);
            return 0;
        });
        return 0;
    } catch (...) { return -1; }
}
