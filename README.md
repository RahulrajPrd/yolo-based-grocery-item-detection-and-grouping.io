# 🛒 AI Product Detection & Grouping (Flask + YOLOv11 + SAHI)

A tiny web app to upload shelf images, detect retail products, group them by category, and show pretty visual results — fast and locally.

---

## ✨ What you get

* 📤 Upload **multiple** images
* 🔎 YOLOv11 + SAHI product detection
* 📊 Category-wise counts
* 🖼️ Output images with boxes saved & displayed
* 🎨 Friendly Bootstrap UI

---

## 🧰 Tech Stack

* **Flask** (web server & pages)
* **YOLOv11** via **Ultralytics** + **SAHI** (detection + slicing)
* **OpenCV** (image IO)
* **Bootstrap 5** (styling)

---

## 📦 Project Structure

```
project/
├─ app.py
├─ model/
│  └─ best.pt              # your trained YOLO model
├─ static/
│  ├─ images/               # uploads
│  └─ results/              # predictions (.png)
├─ templates/
│  ├─ index.html            # upload page
│  └─ result.html           # results page
├─ requirements.txt
└─ README.md
```

---

## 🚀 Quickstart (Local)

> ✅ Works on Windows, macOS, and Linux. Python 3.9+ recommended.

### 1) Clone

```bash
git clone https://github.com/your-username/ai-product-detection.git
cd ai-product-detection
```

### 2) Create & activate virtual env

```bash
# macOS/Linux
python -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

### 4) Add your model

Put your trained YOLO weights at: `model/best.pt`

### 5) Run

```bash
python app.py
```

### 6) Open the app

* Visit: [http://127.0.0.1:5000](http://127.0.0.1:5000)
* Upload 1+ images → **Upload & Detect**
* See category counts + output images

---

## 🧠 How it works (small peek)

1. Flask receives uploaded images → saves to `static/images/`
2. SAHI loads your YOLOv11 model (`model/best.pt`)
3. For each image:

   * Runs detection
   * Converts detections to category names
   * Tallies counts per category
   * Saves drawn predictions to `static/results/<name>_pred.png`
4. Results page shows:

   * A **Category Counts** list
   * All **output images** with boxes

---

## 📝 Input & Output

* **Input:** JPEG/PNG images uploaded via the web form
* **Output:**

  * **Visuals:** `static/results/<original_name>_pred.png`
  * **On page:** Category counts + predicted images

---

## 🧩 Troubleshooting

**Images saved but not visible in the page?**

* Ensure the saved filenames match the displayed names:

  * We let SAHI add `.png` automatically:

    * `file_name = "<base>_pred"` (no `.png` here)
    * Display as `"<base>_pred.png"`
* Confirm files actually exist in `static/results/`
* Open one directly in your browser:

  * `http://127.0.0.1:5000/static/results/<your_file>.png`

**Double extension like `example.png.png`?**

* Don’t pass `.png` to `export_visuals(file_name=...)`
* Use `file_name="example_pred"` and display `"example_pred.png"`

---

## 🛠️ Requirements

Install from `requirements.txt`:

```
flask
ultralytics
sahi
opencv-python
matplotlib
```

---


## Author

Rahul Raj Parida
