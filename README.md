# Aplikasi Prediksi Kategori Harga Mobil

Aplikasi web berbasis Flask untuk memprediksi apakah harga mobil masuk kategori **Harga Tinggi** atau **Harga Rendah** menggunakan model Gaussian Naive Bayes.

## Fitur

- 🚗 Prediksi kategori harga mobil berdasarkan harga
- 📊 Visualisasi data dengan chart interaktif
- 🎨 Tampilan modern dan responsif
- 🤖 Model Machine Learning: Gaussian Naive Bayes

## Cara Menjalankan Lokal

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Train model (jika belum ada model.pkl dan scaler.pkl):**
```bash
python train_model.py
```

3. **Jalankan aplikasi:**
```bash
python app.py
```

4. **Buka browser:**
```
http://localhost:5000
```

## Deploy ke Railway

1. **Siapkan file deployment:**
   - `requirements.txt` ✅
   - `Procfile` ✅
   - `runtime.txt` ✅

2. **Push ke GitHub:**
```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin <your-github-repo-url>
git push -u origin main
```

3. **Deploy di Railway:**
   - Buka [railway.app](https://railway.app)
   - Login dengan GitHub
   - Klik "New Project" → "Deploy from GitHub repo"
   - Pilih repository Anda
   - Railway akan otomatis detect Flask dan deploy

4. **Pastikan file penting sudah ada:**
   - ✅ `app.py`
   - ✅ `model.pkl` (hasil training)
   - ✅ `scaler.pkl` (hasil training)
   - ✅ `data_car.csv`
   - ✅ `templates/` folder

5. **Environment Variables (optional):**
   - Railway akan otomatis set `PORT`
   - Jika perlu custom domain, tambahkan di Railway settings

## Struktur Project

```
.
├── app.py                 # Flask application
├── train_model.py         # Script untuk training model
├── model.pkl             # Model yang sudah ditraining
├── scaler.pkl            # Scaler yang sudah ditraining
├── data_car.csv          # Dataset mobil
├── requirements.txt      # Dependencies
├── Procfile              # Railway deployment config
├── runtime.txt           # Python version
├── templates/
│   ├── index.html        # Halaman prediksi
│   └── visualisasi.html  # Halaman visualisasi
└── README.md             # Dokumentasi
```

## Model Information

- **Algorithm:** Gaussian Naive Bayes
- **Features:** Price (scaled dengan MinMaxScaler)
- **Target:** HighPrice (1 jika Price > median, 0 jika sebaliknya)
- **Preprocessing:** MinMaxScaler untuk normalisasi harga

## License

MIT License


