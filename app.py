import os
import cv2
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
from sahi import AutoDetectionModel
from sahi.predict import get_prediction

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/images'
app.config['RESULT_FOLDER'] = 'static/results'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

model_path = 'model/best.pt'

# Load YOLOv11 model through SAHI
detection_model = AutoDetectionModel.from_pretrained(
    model_type="yolov11",
    model_path=model_path,
    confidence_threshold=0.3,
    device="cuda:0" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
)

CATEGORY = {
    'Childcare & Baby Products': 0, 'Chocolates': 0, 'Cookies & Biscuits': 0,
    'Face Wash & Cleansers': 0, 'Feminine Hygiene': 0, 'Hair Oils & Treatments': 0,
    'Handwash & Sanitizers': 0, 'Laundry & Washing Powders': 0,
    'Liquor & Alcoholic Beverages': 0, 'Meat & Poultry': 0,
    'Milk & Dietary Supplements': 0, 'Perfumes & Fragrances': 0,
    'Sauces & Mayonnaise': 0, 'Shampoos': 0
}


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Reset category counts for every request
        category_count = dict.fromkeys(CATEGORY.keys(), 0)
        result_files = []

        files = request.files.getlist("images")
        for file in files:
            filename = secure_filename(file.filename)
            img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(img_path)

            # Run prediction
            prediction = get_prediction(img_path, detection_model)
            coco_anns = prediction.to_coco_annotations()

            # Update category counts
            for product in coco_anns:
                if product['category_name'] in category_count:
                    category_count[product['category_name']] += 1

            # Save prediction image into static/results
            base_name = os.path.splitext(filename)[0]
            output_name = f"{base_name}_pred"
            save_path = os.path.join(app.config['RESULT_FOLDER'], output_name)

            prediction.export_visuals(
                export_dir=app.config['RESULT_FOLDER'],
                file_name=output_name
            )

            # Store only the filename (not full path) for HTML
            result_files.append(f"{output_name}.png")

            # Debugging
            print("Saved file to:", save_path)

        return render_template("result.html",
                               result_files=result_files,
                               category_count=category_count)

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
