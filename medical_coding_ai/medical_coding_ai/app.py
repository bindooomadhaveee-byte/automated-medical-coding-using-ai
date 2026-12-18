"""Simple Flask web app: paste a clinical note, get ICD-10 code suggestions."""
from flask import Flask, render_template, request, jsonify
from src.predict import predict_codes

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    note, results = "", None
    if request.method == "POST":
        note = request.form.get("note", "").strip()
        if note:
            results = predict_codes(note)
    return render_template("index.html", note=note, results=results)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    note = data.get("note", "").strip()
    if not note:
        return jsonify({"error": "Field 'note' is required"}), 400
    return jsonify({"predictions": predict_codes(note)})


if __name__ == "__main__":
    app.run(debug=True)
