# Panduan Deployment ke Streamlit Community Cloud

Aplikasi Credit Score Classification ini dirancang untuk dapat di-deploy secara instan ke layanan hosting gratis **Streamlit Community Cloud**.

## 1. Konsep Automasi Update (Continuous Deployment)
Streamlit Cloud terhubung langsung dengan repositori GitHub Anda melalui **Webhook**. 
Artinya, Anda **tidak perlu mengonfigurasi GitHub Actions khusus untuk men-deploy aplikasi**. Saat Anda melakukan `git push` ke branch `main`, Github akan langsung mengirimkan sinyal ke Streamlit Cloud, dan Streamlit akan menarik kode terbaru lalu me-restart *server* secara otomatis (Continuous Deployment).

Sedangkan file `.github/workflows/ci.yml` yang ada pada repositori ini bertugas sebagai **Continuous Integration (CI)** yang akan mengecek apakah kode Python Anda memiliki *Syntax Error* atau rusak sebelum di-deploy.

## 2. Langkah-Langkah Deployment

### A. Push ke GitHub
Karena model Anda berukuran `~3.5 MB` (jauh di bawah batas 100 MB), Anda tidak memerlukan Git LFS. Lakukan push standar:
1. Buka Terminal/CMD di folder proyek ini.
2. Inisialisasi git dan push:
   ```bash
   git init
   git add .
   git commit -m "Initial commit for deployment"
   git branch -M main
   git remote add origin https://github.com/USERNAME_ANDA/NAMA_REPO_ANDA.git
   git push -u origin main
   ```

### B. Hubungkan ke Streamlit Cloud
1. Buka situs [share.streamlit.io](https://share.streamlit.io/) dan login menggunakan akun GitHub Anda.
2. Klik tombol **"New app"** yang ada di pojok kanan atas dasbor.
3. Berikan akses otorisasi agar Streamlit bisa membaca repositori Anda.
4. Isi formulir *deploy*:
   - **Repository:** Pilih repo yang baru saja Anda push.
   - **Branch:** `main`
   - **Main file path:** Ketik `app/app.py`
5. Klik **"Deploy"**.

Selesai! Streamlit akan membuatkan server, meng-install isi dari `requirements.txt`, dan mempublikasikan aplikasi Anda. Link publiknya bisa Anda bagikan ke siapa pun.
