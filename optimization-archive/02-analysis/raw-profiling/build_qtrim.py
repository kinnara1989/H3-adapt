"""Build a private, single-batch BNSD replay library, not a replacement OPP."""
from pathlib import Path
import subprocess
import sys

src = Path(__file__).resolve().parents[2]/'bsa_op_dev/cann_src/block_sparse_attention/op_kernel'
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
regular = (src/'arch35/block_sparse_attention_kernel_arch35_regular.h').read_text()
interface = (src/'block_sparse_attention_kernel_interface.cpp').read_text()
# Preserve the native mask-to-index and cross-core synchronization stages.
regular = regular.replace('taskIdx - preTotalTaskNum;', 'reinterpret_cast<__gm__ uint32_t*>(params.mask)[taskIdx];')
regular = regular.replace('uint32_t rowNum = qSTileSizeAct;',
                          'uint32_t rowNum = reinterpret_cast<__gm__ uint32_t*>(params.blockTables)[xBlockIdx];')
body = interface[interface.index('using namespace BsaKernelArch35;'):interface.index('    bsaRegularKernelArch35(params);')]+ '    bsaRegularKernelArch35(params);\n}\n'
body = body.replace('__global__ __aicore__ void', '__aicore__ inline void')
unit = r'''
#include "kernel_operator.h"
#if __CCE_AICORE__ == 310
// Private replay ABI. Never pass this structure to CANN's native entry point.
struct BlockSparseAttentionTilingData {
    uint32_t batch,numHeads,kvHeads,embeddingSize,firstBatchTaskNum,totalTaskNum,blockShapeX,blockShapeY;
    float scaleValue;
    struct {uint32_t xBlockNumAligned,yBlockNumAligned,avgRowPerSubCore,preActiveSubCoreNum;} BsaMask2IdxTileInfo;
    struct {uint32_t qBaseTile,kvBaseTile;} BsaBaseTileInfo;
    uint32_t useUniformQSeqlen,useUniformKvSeqlen,selectIdxSize,maxQSeqlen,maxKvSeqlen;
    struct {uint32_t mm1L1TileM,mm1L1TileN,mm1L1TileKLeft,mm1L1TileKRight,
        mm2L1TileM,mm2L1TileN,mm2L1TileKLeft,mm2L1TileKRight,qL1BufNum,kL1BufNum,vL1BufNum,pL1BufNum;} BsaMmPhaseL1TileInfo;
};
''' + regular + body + r'''
#endif
extern "C" __global__ __aicore__ void h3trim(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR order,
    GM_ADDR rows, GM_ADDR o, GM_ADDR ws, GM_ADDR lse, GM_ADDR tiling, GM_ADDR route) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if __CCE_AICORE__ == 310
    BsaInferIntfRegular<bfloat16_t,bfloat16_t,float,BsaKernelArch35::Format::BNSD,BsaKernelArch35::Format::BNSD,
        Epilogue::LseMode::OUT_ONLY,Epilogue::LseFormat::BNS1,Gemm::Tile::CopyL0CToUBMode::NO_SPLIT,false>(
        q,k,v,order,rows,o,nullptr,nullptr,route,ws,lse,tiling);
#endif
}
extern "C" void launch(void *stream, uint8_t *q,uint8_t *k,uint8_t *v,uint8_t *order,uint8_t *rows,
    uint8_t *o,uint8_t *ws,uint8_t *lse,uint8_t *tiling,uint8_t *route) {
    h3trim<<<28,nullptr,stream>>>(q,k,v,order,rows,o,ws,lse,tiling,route);
}
'''
(out/'trim.asc').write_text(unit)
subprocess.run(['bisheng','-x','asc','--npu-arch=dav-3510','-O3','-std=c++17','-shared','-fPIC',
                '-I'+str(src/'arch35'),'trim.asc','-o','trim.so'],cwd=out,check=True)
