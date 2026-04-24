def predict_all(cv_model, nlp_model, ml_model,
                img_array=None, text_array=None, structured_array=None):

    results = {}

    # CV Model
    if img_array is not None:
        results["cv"] = float(cv_model.predict(img_array)[0][0])
    else:
        results["cv"] = 0

    # NLP Model
    if text_array is not None:
        results["nlp"] = float(nlp_model.predict_proba(text_array)[0][1])
    else:
        results["nlp"] = 0

    # ML Model
    if structured_array is not None:
        results["ml"] = float(ml_model.predict_proba(structured_array)[0][1])
    else:
        results["ml"] = 0

    return results