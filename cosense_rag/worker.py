# cosense_rag/worker.py
import multiprocessing as mp

from cosense_rag.pipeline import RAGPipeline


def _worker_loop(q_in: mp.Queue, q_out: mp.Queue, cfg: dict[str, str]):
    """サブプロセス側で実行される無限ループ"""
    pipeline = RAGPipeline(**cfg)  # heavy init (#1–#4)
    while True:
        job = q_in.get()
        if job is None:  # Poison pill
            break
        jid, query, save_dir, api_keys = job
        try:
            answer = pipeline.answer(query, save_dir, api_keys)
            q_out.put((jid, answer, None))
        except Exception as e:
            q_out.put((jid, None, str(e)))


def launch_worker(cfg: dict[str, str]) -> tuple[mp.Process, mp.Queue, mp.Queue]:
    """
    常駐 RAG ワーカーを起動し、
      (Process, input Queue, output Queue)
    を返す。
    """
    ctx = mp.get_context("spawn")
    q_in, q_out = ctx.Queue(), ctx.Queue()
    p = ctx.Process(
        target=_worker_loop,
        args=(q_in, q_out, cfg),
        daemon=True,
    )
    p.start()
    return p, q_in, q_out
