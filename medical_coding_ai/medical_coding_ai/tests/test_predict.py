from src.predict import predict_codes


def test_pneumonia():
    out = predict_codes("fever and cough with consolidation on chest x-ray, pneumonia")
    assert out[0]["code"] == "J18.9"


def test_diabetes():
    out = predict_codes("type 2 diabetes with high blood sugar on metformin")
    assert out[0]["code"] == "E11.9"
