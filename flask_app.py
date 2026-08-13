from flask import Flask, jsonify, render_template, request

from credit_model import get_model_accuracy, load_model, predict_risk

app = Flask(__name__)
model = load_model()
accuracy = get_model_accuracy()


@app.route("/", methods=["GET", "POST"])
def home():
    form = {"age": "30", "income": "50000", "loan_amount": "10000"}
    result = None
    error = None

    if request.method == "POST":
        form = {
            "age": request.form.get("age", ""),
            "income": request.form.get("income", ""),
            "loan_amount": request.form.get("loan_amount", ""),
        }
        try:
            result = predict_risk(
                form["age"], form["income"], form["loan_amount"], model=model
            )
        except Exception as exc:
            error = f"Prediction failed: {exc}"

    return render_template(
        "index.html", form=form, result=result, error=error, accuracy=accuracy
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        result = predict_risk(
            data["age"], data["income"], data["loan_amount"], model=model
        )
        return jsonify(result)
    except KeyError:
        return jsonify({"error": "age, income and loan_amount are required"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
