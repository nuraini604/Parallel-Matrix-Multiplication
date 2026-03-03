import argparse
import time
import multiprocessing as mp
import random

def generate_matrix(n, seed=123):
    random.seed(seed)
    return [[random.random() for _ in range(n)] for _ in range(n)]

def matmul_serial(A, B):
    n = len(A)
    Bt = list(zip(*B))
    C = [[0.0]*n for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        for j in range(n):
            Bj = Bt[j]
            s = 0.0
            for k in range(n):
                s += Ai[k] * Bj[k]
            C[i][j] = s
    return C

def _worker_rows(args):
    """Hitung beberapa baris C sekaligus (data parallelism: partisi berdasarkan baris)."""
    A_slice, Bt, row_start = args
    n = len(Bt)
    out_rows = []
    for Ai in A_slice:
        row = [0.0]*n
        for j in range(n):
            Bj = Bt[j]
            s = 0.0
            for k in range(n):
                s += Ai[k] * Bj[k]
            row[j] = s
        out_rows.append(row)
    return (row_start, out_rows)

def matmul_parallel(A, B, workers):
    n = len(A)
    Bt = list(zip(*B))

    # Partisi workers
    chunk = (n + workers - 1) // workers
    tasks = []
    for w in range(workers):
        start = w * chunk
        end = min(start + chunk, n)
        if start >= n:
            break
        tasks.append((A[start:end], Bt, start))

    with mp.Pool(processes=workers) as pool:
        results = pool.map(_worker_rows, tasks)

    # menggabungkan hasil sesuai urutan
    C = [[0.0]*n for _ in range(n)]
    for row_start, rows in results:
        for i, row in enumerate(rows):
            C[row_start + i] = row
    return C

def matrices_close(C1, C2, eps=1e-6):
    n = len(C1)
    for i in range(n):
        for j in range(n):
            if abs(C1[i][j] - C2[i][j]) > eps:
                return False
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="Ukuran matriks NxN")
    parser.add_argument("--workers", type=int, default=4, help="Jumlah proses paralel")
    parser.add_argument("--check", action="store_true", help="Cek hasil paralel vs serial")
    args = parser.parse_args()

    n = args.n
    workers = args.workers

    print(f"Generate matrices A,B ukuran {n}x{n} ...")
    A = generate_matrix(n, seed=1)
    B = generate_matrix(n, seed=2)

    # Serial
    t0 = time.perf_counter()
    C_serial = matmul_serial(A, B)
    t1 = time.perf_counter()
    serial_time = t1 - t0
    print(f"Serial time: {serial_time:.4f} s")

    # Paralel
    t2 = time.perf_counter()
    C_parallel = matmul_parallel(A, B, workers=workers)
    t3 = time.perf_counter()
    parallel_time = t3 - t2
    print(f"Parallel time ({workers} workers): {parallel_time:.4f} s")

    speedup = serial_time / parallel_time if parallel_time > 0 else float("inf")
    print(f"Speedup: {speedup:.2f}x")

    if args.check:
        ok = matrices_close(C_serial, C_parallel)
        print("Check:", "OK (hasil sama)" if ok else "FAILED (beda)")

if __name__ == "__main__":
    mp.freeze_support()
    main()