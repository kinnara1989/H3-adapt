"""Align frequency samples with actual DiT compute intervals on each device."""
from bisect import bisect_left
from pathlib import Path
import sqlite3
from statistics import mean, median

root = Path(__file__).resolve().parents[1]


def db(path):
    return sqlite3.connect(f'file:{path}?mode=ro',uri=True)


def summarize(case, card, samples, tasks, count):
    stamps, freq = zip(*samples)
    for op in ('BlockSparseAttention','MatMulV3'):
        spans = [(s,e) for s,e,name in tasks if name==op]
        assert len(spans)==count
        values = [freq[i] for s,e in spans for i in range(bisect_left(stamps,s),bisect_left(stamps,e))]
        print(case,card,op,count,round(mean(e-s for s,e in spans)/1e6,3),len(values),round(mean(values)),median(values),sep=',')


print('source,device,op,calls,mean_ms,frequency_samples,mean_MHz,median_MHz')
for rank in range(4):
    folder = root/'traces'/f'diffusion_rank{rank}'
    c = db(next(folder.glob('*/ASCEND_PROFILER_OUTPUT/ascend_pytorch*.db')))
    samples = c.execute('SELECT timestampNs,freq FROM AICORE_FREQ WHERE dieId<2 ORDER BY timestampNs')
    tasks = c.execute('''SELECT startNs,endNs,o.value FROM TASK JOIN COMPUTE_TASK_INFO USING(globalTaskId)
        JOIN STRING_IDS o ON o.id=opType JOIN STRING_IDS s ON s.id=inputShapes
        WHERE o.value='BlockSparseAttention' OR (o.value='MatMulV3' AND s.value LIKE '%27408,5376;21504,5376%')''').fetchall()
    summarize('V1_exported',rank+4,samples,tasks,200)
    folder = root.parent/'bench_20261215/ab.QOumuaTi/pool3/traces'/f'diffusion_rank{rank}'
    path = next(folder.glob('*/PROF_*/device_*/sqlite'))
    tasks = db(path/'ai_core_op_summary.db').execute('''SELECT start_time,start_time+duration_time,op_type
        FROM ge_summary JOIN task_time USING(task_id,stream_id) WHERE op_type='BlockSparseAttention'
        OR (op_type='MatMulV3' AND input_shapes LIKE '%12576,5376;21504,5376%')''').fetchall()
    # CANN LowPowerViewer: D-die channel 7 = PPU average; software 0 = DVFS command.
    samples = db(path/'lowpower.db').execute('SELECT timestamp,data7_hard FROM LowPower WHERE die_id<2 ORDER BY timestamp')
    summarize('Omni_PPU',rank+4,samples,tasks,400)
