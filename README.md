Tugas 1 – Parallel Computing (Matrix Multiplication)

1. Tujuan
Menerapkan konsep parallel programming pada operasi matriks (matrix multiplication) dan membandingkan waktu eksekusi serial vs paralel.

2. Konsep yang digunakan
- Data Parallelism: perhitungan matriks hasil C dibagi berdasarkan baris (row partitioning).  
  Setiap worker menghitung sebagian baris matriks C secara bersamaan.
- Thread/Process parallel execution: implementasi memakai multiprocessing (beberapa proses).
- Speedup (Amdahl’s Law): mengukur peningkatan kinerja dengan rumus:
  Speedup = waktu_serial / waktu_paralel  
  Speedup tidak selalu besar karena overhead pembuatan proses, pembagian tugas, dan penggabungan hasil.

3. Struktur program
File utama: `matrix_parallel.py`
- Generate matriks A dan B ukuran NxN (random).
- Hitung C secara serial.
- Hitung C secara paralel (bagi baris matriks A ke beberapa worker).
- Hitung speedup.
- Mode `--check` dipakai untuk memastikan hasil paralel sama dengan serial.

4. Cara menjalankan program
Aktifkan virtual environment:
.\.venv\Scripts\Activate.ps1

Jalankan:
python matrix_parallel.py --n 120 --workers 4 --check
python matrix_parallel.py --n 250 --workers 4
python matrix_parallel.py --n 250 --workers 8
